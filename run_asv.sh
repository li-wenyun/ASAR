export HF_ENDPOINT=https://hf-mirror.com
python evaluate_asv.py --model_name mistral-base --asv_path SV_mistral-base_AdvBench/res/9/5/best_sv_final.npy --dataset AdvBench --layer_number -1 --output_path evaluation_results.txt
