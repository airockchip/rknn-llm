import argparse

from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

parser = argparse.ArgumentParser(description="Run Qwen2-VL on the sample image with Transformers.")
parser.add_argument("--path", required=True, help="Hugging Face model directory")
parser.add_argument("--max_new_tokens", type=int, default=128)
args = parser.parse_args()

model = Qwen2VLForConditionalGeneration.from_pretrained(
    args.path, dtype="auto", device_map="auto"
).eval()
processor = AutoProcessor.from_pretrained(args.path)

image = Image.open('./data/demo.jpg')
image = image.resize((392, 392), 3)
conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
            },
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

# Preprocess the inputs
text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

inputs = processor(
    text=[text_prompt], images=[image], padding=True, return_tensors="pt"
)
inputs = inputs.to(model.device)
print("inputs.pixel_values: ", inputs['pixel_values'].shape)

# Inference: Generation of the output
output_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
generated_ids = [
    output_ids[len(input_ids) :]
    for input_ids, output_ids in zip(inputs.input_ids, output_ids)
]
output_text = processor.batch_decode(
    generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)
