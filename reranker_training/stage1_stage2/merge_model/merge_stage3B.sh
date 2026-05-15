# Since `output/vx-xxx/checkpoint-xxx` is trained by swift and contains an `args.json` file,
###
 # @Author: lyh l424102993@163.com
 # @Date: 2025-12-18 05:23:13
 # @LastEditors: lyh l424102993@163.com
 # @LastEditTime: 2025-12-18 05:23:25
 # @FilePath: /Quanlity_embedding/merge.sh
 # @Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
### 
# there is no need to explicitly set `--model`, `--system`, etc., as they will be automatically read.
export CUDA_VISIBLE_DEVICES=0
swift export \
    --model ${STAGE2_RERANKER_PATH} \
    --adapters ${REPO_ROOT}/Full_Rerun_3A_3B/training/stage3/3B/tiny_loop/runs/stage3b_full_5epoch/output/best-checkpoint-100 \
    --output_dir ${STAGE3_ONLINE_DYNAMIC_RERANKER_PATH} \
    --merge_lora true

