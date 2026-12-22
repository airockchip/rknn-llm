import argparse
from pathlib import Path

from rkllm.api import RKLLM

parser = argparse.ArgumentParser(description="Export the language model of a multimodal model.")
parser.add_argument('--path', default='Qwen/Qwen2-VL-2B-Instruct', help='Hugging Face model directory')
parser.add_argument('--target-platform', default='rk3588')
parser.add_argument('--num_npu_core', type=int, default=3)
parser.add_argument('--quantized_dtype', default='w8a8')
parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
parser.add_argument('--dataset', type=Path, default=Path('data/llm_inputs.json'),
                    help='Calibration manifest from data/make_input_embeds_for_quantize.py')
parser.add_argument('--savepath', type=Path, help='Output .rkllm file')
args = parser.parse_args()

if not args.dataset.is_file():
    parser.error(f"Missing {args.dataset}. Run data/make_input_embeds_for_quantize.py first.")

savepath = args.savepath
if savepath is None:
    name = Path(args.path).name.lower()
    savepath = Path('rkllm') / f"{name}_{args.quantized_dtype}_{args.target_platform}.rkllm"
savepath.parent.mkdir(parents=True, exist_ok=True)

llm = RKLLM()
if llm.load_huggingface(model=args.path, device=args.device) != 0:
    raise SystemExit('Failed to load the model.')

ret = llm.build(do_quantization=True, optimization_level=1, quantized_dtype=args.quantized_dtype,
                quantized_algorithm='normal', target_platform=args.target_platform,
                num_npu_core=args.num_npu_core, dataset=str(args.dataset))
if ret != 0:
    raise SystemExit('Failed to build the model.')

if llm.export_rkllm(str(savepath)) != 0:
    raise SystemExit('Failed to export the model.')
print(f"Saved {savepath}")
