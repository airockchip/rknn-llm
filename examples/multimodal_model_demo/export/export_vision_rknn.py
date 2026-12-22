from rknn.api import RKNN
import numpy as np
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--path', type=str, default='./onnx/qwen2_5-vl-3b_vision.onnx', help='model path', required=False)
parser.add_argument('--model_name', type=str, default='qwen2_5-vl-3b',
                    choices=['minicpm-v-2_6', 'qwen2-vl', 'qwen2_5-vl-3b', 'qwen3-vl', 'qwen3.5', 'smolvlm', 'internvl3-1b', 'deepseekocr', 'gemma-4'],
                    help='model name', required=True)
parser.add_argument('--target-platform', type=str, default='rk3588', help='target platform', required=False)
parser.add_argument('--batch_size', type=int, default=1, help='batch size', required=False)
parser.add_argument('--height', type=int, help='image height', required=False)
parser.add_argument('--width', type=int, help='image width', required=False)

args = parser.parse_args()

model_path = args.path
target_platform = args.target_platform
modelname = args.model_name

# Qwen2-VL uses a fixed grid exported into the graph. The other models
# use 448 by default. Both dimensions must match the ONNX export.
default_size = 392 if modelname == 'qwen2-vl' else 448
if args.height is None:
    args.height = default_size
if args.width is None:
    args.width = default_size

if modelname in ('qwen2-vl', 'qwen2_5-vl-3b'):
    mean_value = [[0.48145466 * 255, 0.4578275 * 255, 0.40821073 * 255]]
    std_value = [[0.26862954 * 255, 0.26130258 * 255, 0.27577711 * 255]]
elif modelname == 'internvl3-1b':
    mean_value = [[0.485 * 255, 0.456 * 255, 0.406 * 255]]
    std_value = [[0.229 * 255, 0.224 * 255, 0.225 * 255]]
elif modelname == 'gemma-4':
    mean_value = [[0, 0, 0]]
    std_value = [[255, 255, 255]]
else:
    mean_value = [[0.5 * 255, 0.5 * 255, 0.5 * 255]]
    std_value = [[0.5 * 255, 0.5 * 255, 0.5 * 255]]

if modelname == 'qwen2-vl':
    if min(args.height, args.width, args.batch_size) < 1 or args.height % 28 or args.width % 28:
        parser.error('Qwen2-VL requires a positive batch size and dimensions divisible by 28.')
    inputs = ['pixel']
    input_size_list = [[args.batch_size, 3, args.height, args.width]]
    input_initial_val = None
    op_target = None
elif modelname == 'qwen2_5-vl-3b':
    inputs = ['pixel', 'grid_thw']
    input_size_list = [[args.batch_size, 3, args.height, args.width], [1,3]]
    grid_t = args.batch_size//2 if args.batch_size % 2 == 0 else (args.batch_size + 1)//2
    input_initial_val = [None, np.array([[grid_t, args.height//14, args.width//14]], dtype=np.int64)]
    op_target = {"/vpm/patch_embed/proj/Conv_output_0_conv_tp_sw": 'cpu'}
elif modelname == 'qwen3-vl' or modelname == 'qwen3.5':
    inputs = ['pixel', 'grid_thw']
    input_size_list = [[args.batch_size, 3, args.height, args.width], [1,3]]
    grid_t = args.batch_size//2 if args.batch_size % 2 == 0 else (args.batch_size + 1)//2
    input_initial_val = [None, np.array([[grid_t, args.height//16, args.width//16]], dtype=np.int64)]
    op_target = None
elif modelname == 'gemma-4':
    patch_size = 16
    align_size = 48
    align_h = (args.height + align_size - 1) // align_size * align_size
    align_w = (args.width + align_size - 1) // align_size * align_size
    num_patches_h = align_h // patch_size
    num_patches_w = align_w // patch_size
    num_patches = num_patches_h * num_patches_w
    y, x = np.meshgrid(np.arange(num_patches_h), np.arange(num_patches_w), indexing='ij')
    fake_pos_ids = np.stack([x, y], axis=-1).reshape(1, -1, 2).astype(np.int64)
    inputs = ['pixel', 'pixel_position_ids']
    input_size_list = [[args.batch_size, 3, align_h, align_w], [1, num_patches, 2]]
    input_initial_val = [None, fake_pos_ids]
    op_target = None
else:
    inputs = ['pixel']
    input_size_list = [[args.batch_size, 3, args.height, args.width]]
    input_initial_val = None
    op_target = None

if modelname == 'deepseekocr':
    disable_rules=['convert_rs_add_rs_to_rs_gather_elements']
else:
    disable_rules=[]

rknn = RKNN(verbose=False)
try:
    rknn.config(disable_rules=disable_rules, target_platform=target_platform,
                mean_values=mean_value, std_values=std_value, op_target=op_target)
    if rknn.load_onnx(model_path, inputs=inputs, input_size_list=input_size_list,
                      input_initial_val=input_initial_val) != 0:
        raise SystemExit('Failed to load the vision ONNX model.')
    if rknn.build(do_quantization=False, dataset=None) != 0:
        raise SystemExit('Failed to build the vision encoder.')
    os.makedirs("rknn", exist_ok=True)
    name = os.path.splitext(os.path.basename(model_path))[0]
    output = os.path.join("rknn", f"{name}_{target_platform}.rknn")
    if rknn.export_rknn(output) != 0:
        raise SystemExit('Failed to export the vision encoder.')
    print(f"Saved {output}")
finally:
    rknn.release()
