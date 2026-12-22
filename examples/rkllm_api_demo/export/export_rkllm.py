# SPDX-License-Identifier: Apache-2.0
import argparse
from pathlib import Path

from rkllm.api import RKLLM

parser = argparse.ArgumentParser(description="Export a W8A8 language model for Rockchip NPUs.")
parser.add_argument('--path', required=True, help='Hugging Face model directory')
parser.add_argument('--target-platform', default='rk3588')
parser.add_argument('--num_npu_core', type=int, default=3)
parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
parser.add_argument('--dataset', type=Path, default=Path('data_quant.json'),
                    help='Calibration samples from generate_data_quant.py')
parser.add_argument('--savepath', type=Path, help='Output .rkllm file')
args = parser.parse_args()

if not args.dataset.is_file():
    parser.error(f"Missing {args.dataset}. Run generate_data_quant.py first.")

savepath = args.savepath or Path(f"{Path(args.path).name}_W8A8_{args.target_platform.upper()}.rkllm")
savepath.parent.mkdir(parents=True, exist_ok=True)

llm = RKLLM()
if llm.load_huggingface(model=args.path, device=args.device, dtype='float32') != 0:
    raise SystemExit('Failed to load the model.')

ret = llm.build(do_quantization=True, optimization_level=1, quantized_dtype='w8a8',
                quantized_algorithm='normal', target_platform=args.target_platform,
                num_npu_core=args.num_npu_core, dataset=str(args.dataset))
if ret != 0:
    raise SystemExit('Failed to build the model.')

if llm.export_rkllm(str(savepath)) != 0:
    raise SystemExit('Failed to export the model.')
print(f"Saved {savepath}")
