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
    --adapters ${REPO_ROOT}/Full_Rerun_3A_3B/training/stage3/tiny_loop/runs/stage3a_full_5round/output/round0/v0-20260428-171757/checkpoint-30 \
    --output_dir ${STAGE3_EPOCH_DYNAMIC_RERANKER_PATH} \
    --merge_lora true

