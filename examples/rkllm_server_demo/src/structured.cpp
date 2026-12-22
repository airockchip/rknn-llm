// Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
// Use and redistribution are subject to the LICENSE file in the repository root.

#include "structured.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <regex>
#include <sstream>

namespace rkllm_server {

namespace {

std::string trim_copy(const std::string& value) {
    const std::size_t first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const std::size_t last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string path_join(const std::string& path, const std::string& child) {
    if (path.empty()) return child;
    if (!child.empty() && child[0] == '[') return path + child;
    return path + "." + child;
}

bool schema_type_matches(const std::string& type, const OrderedJson& value) {
    if (type == "null") return value.is_null();
    if (type == "object") return value.is_object();
    if (type == "array") return value.is_array();
    if (type == "string") return value.is_string();
    if (type == "boolean") return value.is_boolean();
    if (type == "integer") return value.is_number_integer();
    if (type == "number") return value.is_number();
    return false;
}

std::size_t utf8_length(const std::string& text) {
    std::size_t length = 0;
    for (unsigned char ch : text) {
        if ((ch & 0xc0u) != 0x80u) ++length;
    }
    return length;
}

bool validate_node(
    const OrderedJson& root,
    const OrderedJson& schema,
    const OrderedJson& value,
    const std::string& path,
    std::string* error, unsigned depth = 0) {
    if (depth > 64) {
        *error = path + ": schema nesting or $ref recursion exceeds 64 levels";
        return false;
    }
    if (schema.is_boolean()) {
        if (!schema.get<bool>()) {
            *error = path + ": value is rejected by the schema";
            return false;
        }
        return true;
    }
    if (!schema.is_object()) {
        *error = path + ": JSON Schema node must be an object or boolean";
        return false;
    }

    if (schema.contains("$ref")) {
        if (!schema["$ref"].is_string()) {
            *error = path + ": $ref must be a string";
            return false;
        }
        const std::string ref = schema["$ref"].get<std::string>();
        if (ref != "#" && ref.compare(0, 2, "#/") != 0) {
            *error = path + ": only local $ref values are supported";
            return false;
        }
        const OrderedJson::json_pointer pointer(ref.substr(1));
        const OrderedJson& target = root.at(pointer);
        return validate_node(root, target, value, path, error, depth + 1);
    }

    if (schema.contains("const") && value != schema["const"]) {
        *error = path + ": does not equal const value";
        return false;
    }
    if (schema.contains("enum")) {
        if (!schema["enum"].is_array()) {
            *error = path + ": enum must be an array";
            return false;
        }
        bool found = false;
        for (std::size_t i = 0; i < schema["enum"].size(); ++i) {
            if (value == schema["enum"].at(i)) {
                found = true;
                break;
            }
        }
        if (!found) {
            *error = path + ": value is not in enum";
            return false;
        }
    }

    if (schema.contains("type")) {
        const OrderedJson& type = schema["type"];
        bool matched = false;
        if (type.is_string()) {
            matched = schema_type_matches(type.get<std::string>(), value);
        } else if (type.is_array()) {
            for (std::size_t i = 0; i < type.size(); ++i) {
                if (type.at(i).is_string() &&
                    schema_type_matches(type.at(i).get<std::string>(), value)) {
                    matched = true;
                    break;
                }
            }
        } else {
            *error = path + ": type must be a string or array";
            return false;
        }
        if (!matched) {
            *error = path + ": value has the wrong JSON type";
            return false;
        }
    }

    if (schema.contains("allOf")) {
        if (!schema["allOf"].is_array()) {
            *error = path + ": allOf must be an array";
            return false;
        }
        for (std::size_t i = 0; i < schema["allOf"].size(); ++i) {
            if (!validate_node(root, schema["allOf"].at(i), value, path, error, depth + 1)) {
                return false;
            }
        }
    }
    if (schema.contains("anyOf")) {
        if (!schema["anyOf"].is_array()) {
            *error = path + ": anyOf must be an array";
            return false;
        }
        bool matched = false;
        for (std::size_t i = 0; i < schema["anyOf"].size(); ++i) {
            std::string ignored;
            if (validate_node(root, schema["anyOf"].at(i), value, path, &ignored, depth + 1)) {
                matched = true;
                break;
            }
        }
        if (!matched) {
            *error = path + ": does not match any anyOf branch";
            return false;
        }
    }
    if (schema.contains("oneOf")) {
        if (!schema["oneOf"].is_array()) {
            *error = path + ": oneOf must be an array";
            return false;
        }
        int matches = 0;
        for (std::size_t i = 0; i < schema["oneOf"].size(); ++i) {
            std::string ignored;
            if (validate_node(root, schema["oneOf"].at(i), value, path, &ignored, depth + 1)) {
                ++matches;
            }
        }
        if (matches != 1) {
            *error = path + ": must match exactly one oneOf branch";
            return false;
        }
    }
    if (schema.contains("not")) {
        std::string ignored;
        if (validate_node(root, schema["not"], value, path, &ignored, depth + 1)) {
            *error = path + ": matches a schema in not";
            return false;
        }
    }

    if (value.is_object()) {
        const OrderedJson& object = value;
        if (schema.contains("required")) {
            if (!schema["required"].is_array()) {
                *error = path + ": required must be an array";
                return false;
            }
            for (std::size_t i = 0; i < schema["required"].size(); ++i) {
                if (!schema["required"].at(i).is_string()) continue;
                const std::string key =
                    schema["required"].at(i).get<std::string>();
                if (!object.contains(key)) {
                    *error = path_join(path, key) + ": required property missing";
                    return false;
                }
            }
        }
        const OrderedJson properties = schema.value(
            "properties", OrderedJson::object());
        if (properties.is_object()) {
            for (OrderedJson::const_iterator it = properties.begin();
                 it != properties.end(); ++it) {
                if (!object.contains(it.key())) continue;
                if (!validate_node(root, it.value(), object[it.key()],
                                   path_join(path, it.key()), error, depth + 1)) {
                    return false;
                }
            }
        }
        if (schema.contains("additionalProperties") &&
            schema["additionalProperties"].is_boolean() &&
            !schema["additionalProperties"].get<bool>()) {
            for (OrderedJson::const_iterator it = object.begin();
                 it != object.end(); ++it) {
                if (!properties.is_object() || !properties.contains(it.key())) {
                    *error = path_join(path, it.key()) +
                             ": additional property is not allowed";
                    return false;
                }
            }
        }
    } else if (value.is_array()) {
        if (schema.contains("items")) {
            for (std::size_t i = 0; i < value.size(); ++i) {
                if (!validate_node(root, schema["items"], value.at(i),
                                   path + "[" + std::to_string(i) + "]",
                                   error, depth + 1)) {
                    return false;
                }
            }
        }
        if (schema.contains("minItems") &&
            value.size() < schema["minItems"].get<std::size_t>()) {
            *error = path + ": array has fewer than minItems";
            return false;
        }
        if (schema.contains("maxItems") &&
            value.size() > schema["maxItems"].get<std::size_t>()) {
            *error = path + ": array has more than maxItems";
            return false;
        }
    } else if (value.is_string()) {
        const std::string text = value.get<std::string>();
        const std::size_t length = utf8_length(text);
        if (schema.contains("minLength") &&
            length < schema["minLength"].get<std::size_t>()) {
            *error = path + ": string is shorter than minLength";
            return false;
        }
        if (schema.contains("maxLength") &&
            length > schema["maxLength"].get<std::size_t>()) {
            *error = path + ": string is longer than maxLength";
            return false;
        }
        if (schema.contains("pattern")) {
            try {
                const std::regex pattern(
                    schema["pattern"].get<std::string>());
                if (!std::regex_search(text, pattern)) {
                    *error = path + ": string does not match pattern";
                    return false;
                }
            } catch (const std::regex_error&) {
                *error = path + ": schema pattern is not supported";
                return false;
            }
        }
    } else if (value.is_number()) {
        const double number = value.get<double>();
        if (schema.contains("minimum") &&
            number < schema["minimum"].get<double>()) {
            *error = path + ": number is below minimum";
            return false;
        }
        if (schema.contains("maximum") &&
            number > schema["maximum"].get<double>()) {
            *error = path + ": number is above maximum";
            return false;
        }
        if (schema.contains("exclusiveMinimum") &&
            number <= schema["exclusiveMinimum"].get<double>()) {
            *error = path + ": number is not above exclusiveMinimum";
            return false;
        }
        if (schema.contains("exclusiveMaximum") &&
            number >= schema["exclusiveMaximum"].get<double>()) {
            *error = path + ": number is not below exclusiveMaximum";
            return false;
        }
        if (schema.contains("multipleOf")) {
            const double divisor = schema["multipleOf"].get<double>();
            if (!(divisor > 0.0) || !std::isfinite(divisor)) {
                *error = path + ": multipleOf must be a positive number";
                return false;
            }
            const double quotient = number / divisor;
            if (std::fabs(quotient - std::floor(quotient + 0.5)) > 1e-8) {
                *error = path + ": number is not a multipleOf";
                return false;
            }
        }
    }
    return true;
}

const OrderedJson* find_tool(const OrderedJson& tools,
                             const std::string& name) {
    if (!tools.is_array()) return NULL;
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const OrderedJson& tool = tools.at(i);
        if (tool.is_object() && tool.contains("function") &&
            tool["function"].is_object() &&
            tool["function"].value("name", "") == name) {
            return &tool["function"];
        }
    }
    return NULL;
}

bool parse_arguments(const OrderedJson& raw, std::string* arguments,
                     std::string* error) {
    if (raw.is_string()) {
        const std::string text = trim_copy(raw.get<std::string>());
        if (text.empty()) {
            *arguments = "{}";
            return true;
        }
        try {
            *arguments = OrderedJson::parse(text).dump();
            return true;
        } catch (const std::exception&) {
            *error = "tool arguments string is not valid JSON";
            return false;
        }
    }
    if (raw.is_object() || raw.is_array()) {
        *arguments = raw.dump();
        return true;
    }
    *error = "tool arguments must be a JSON value or JSON string";
    return false;
}

bool parse_json_tool_call(const std::string& body, ToolCall* call,
                          std::string* error) {
    OrderedJson object;
    try {
        object = OrderedJson::parse(body);
    } catch (const std::exception&) {
        return false;
    }
    if (!object.is_object()) return false;
    OrderedJson function = object;
    if (object.contains("function")) {
        if (!object["function"].is_object()) {
            *error = "function must be an object";
            return true;
        }
        function = object["function"];
    }
    if (!function.contains("name") || !function["name"].is_string()) {
        *error = "tool call is missing function name";
        return true;
    }
    call->name = function["name"].get<std::string>();
    if (!function.contains("arguments")) {
        call->arguments = "{}";
        return true;
    }
    return parse_arguments(function["arguments"], &call->arguments, error);
}

bool parse_xml_tool_call(const std::string& body, ToolCall* call,
                         std::string* error) {
    (void)error;
    static const std::regex function_re(
        "<function(?:=|\\s+name=[\"'])([^>\"']+)[\"']?\\s*>");
    std::smatch function_match;
    if (!std::regex_search(body, function_match, function_re)) return false;
    call->name = trim_copy(function_match[1].str());
    OrderedJson arguments = OrderedJson::object();
    static const std::regex parameter_re(
        "<parameter=([^>]+)>([\\s\\S]*?)</parameter>");
    std::string::const_iterator begin = body.begin();
    const std::string::const_iterator end = body.end();
    for (std::sregex_iterator it(begin, end, parameter_re), last;
         it != last; ++it) {
        const std::string key = trim_copy((*it)[1].str());
        const std::string raw = trim_copy((*it)[2].str());
        try {
            arguments[key] = OrderedJson::parse(raw);
        } catch (const std::exception&) {
            arguments[key] = raw;
        }
    }
    call->arguments = arguments.dump();
    return true;
}

}  // namespace

bool json_schema_validate(const OrderedJson& schema,
                          const OrderedJson& value,
                          std::string* error) {
    error->clear();
    try {
        return validate_node(schema, schema, value, "$", error);
    } catch (const OrderedJson::exception& exc) {
        *error = std::string("invalid JSON Schema: ") + exc.what();
        return false;
    }
}

bool json_schema_validate_tool_parameters(
    const OrderedJson& tools, const std::string& name,
    const OrderedJson& arguments, std::string* error) {
    const OrderedJson* function = find_tool(tools, name);
    if (!function) {
        *error = "model selected an undefined tool: " + name;
        return false;
    }
    if (!function->contains("parameters")) {
        return true;
    }
    return json_schema_validate((*function)["parameters"], arguments, error);
}

std::string json_schema_prompt(const OrderedJson& schema) {
    std::ostringstream out;
    out << "Return exactly one JSON value and nothing else. Do not use "
           "Markdown fences or commentary. The value must validate against "
           "this JSON Schema:\n"
        << schema.dump(2);
    return out.str();
}

bool parse_json_output(const std::string& text, OrderedJson* value,
                       std::string* cleaned, std::string* error) {
    std::string candidate = trim_copy(text);
    const std::size_t fence = candidate.find("```");
    if (fence != std::string::npos) {
        std::size_t start = candidate.find('\n', fence);
        if (start != std::string::npos) {
            ++start;
            const std::size_t end = candidate.find("```", start);
            if (end != std::string::npos) {
                candidate = trim_copy(candidate.substr(start, end - start));
            }
        }
    }

    try {
        *value = OrderedJson::parse(candidate);
        *cleaned = candidate;
        return true;
    } catch (const std::exception&) {
        const std::size_t object = candidate.find('{');
        const std::size_t array = candidate.find('[');
        std::size_t start = std::string::npos;
        if (object != std::string::npos &&
            (array == std::string::npos || object < array)) {
            start = object;
        } else {
            start = array;
        }
        if (start != std::string::npos) {
            const char open = candidate[start];
            const char close = open == '{' ? '}' : ']';
            std::size_t best = std::string::npos;
            int depth = 0;
            bool in_string = false;
            bool escaped = false;
            for (std::size_t i = start; i < candidate.size(); ++i) {
                const char ch = candidate[i];
                if (in_string) {
                    if (escaped) {
                        escaped = false;
                    } else if (ch == '\\') {
                        escaped = true;
                    } else if (ch == '"') {
                        in_string = false;
                    }
                    continue;
                }
                if (ch == '"') {
                    in_string = true;
                } else if (ch == open) {
                    ++depth;
                } else if (ch == close) {
                    --depth;
                    if (depth == 0) {
                        best = i;
                        break;
                    }
                }
            }
            if (best != std::string::npos) {
                candidate = candidate.substr(start, best - start + 1);
                try {
                    *value = OrderedJson::parse(candidate);
                    *cleaned = candidate;
                    return true;
                } catch (const std::exception&) {
                }
            }
        }
    }
    *error = "model output does not contain a valid JSON value";
    return false;
}

bool parse_tool_calls(const std::string& text, const OrderedJson& tools,
                      bool parallel_tool_calls,
                      std::vector<ToolCall>* calls,
                      std::string* cleaned_text,
                      std::string* error) {
    error->clear();
    calls->clear();
    std::string remaining = text;
    std::size_t search = 0;
    while (true) {
        const std::size_t begin = remaining.find("<tool_call>", search);
        if (begin == std::string::npos) break;
        const std::size_t body_begin = begin + 11;
        const std::size_t end = remaining.find("</tool_call>", body_begin);
        if (end == std::string::npos) {
            *error = "unterminated <tool_call> block";
            return false;
        }
        const std::string body =
            trim_copy(remaining.substr(body_begin, end - body_begin));
        ToolCall call;
        bool recognized = parse_json_tool_call(body, &call, error);
        if (!error->empty()) return false;
        if (!recognized) {
            recognized = parse_xml_tool_call(body, &call, error);
        }
        if (!recognized || !error->empty()) {
            if (error->empty()) *error = "unsupported tool_call encoding";
            return false;
        }

        OrderedJson arguments;
        try {
            arguments = OrderedJson::parse(call.arguments);
        } catch (const std::exception&) {
            *error = "tool arguments are not valid JSON";
            return false;
        }
        if (!json_schema_validate_tool_parameters(
                tools, call.name, arguments, error)) {
            return false;
        }
        calls->push_back(call);
        if (!parallel_tool_calls && calls->size() > 1) {
            *error = "parallel_tool_calls=false permits at most one tool call";
            return false;
        }
        remaining.erase(begin, end + 12 - begin);
        search = begin;
    }
    *cleaned_text = trim_copy(remaining);
    return true;
}

std::string compact_json_string(const OrderedJson& value) {
    return value.dump();
}

}  // namespace rkllm_server
