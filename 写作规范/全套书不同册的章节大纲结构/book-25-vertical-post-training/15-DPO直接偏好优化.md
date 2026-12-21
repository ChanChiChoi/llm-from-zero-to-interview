# 第十五章：用 DPO 直接优化偏好而不单独训练 Reward Model

本章使用已审核的 chosen/rejected 数据把 SFT 模型直接推向偏好较高回答。DPO 通过 policy 与 reference 的 log probability 差构造隐式奖励式目标；它改变训练路径，不消除偏好数据质量、beta 选择、参考模型和过拟合问题。

## 15.1 理解 policy/reference 与偏好目标

说明 prompt、chosen、rejected、当前 policy、reference policy 和 beta 在 DPO loss 中的角色；解释为什么 reference log-prob 参与比较、模型怎样提高 chosen 相对 rejected 的概率。机制以可追踪的回答对为核心，不用抽象公式替代计算对象。

## 15.2 准备 prompt/response 与 chat template

将已审偏好对转为 DPO trainer 接受的显式 prompt 格式，确保 chosen/rejected 的 assistant completion 边界一致。检查截断、EOS、prompt mask、reference checkpoint 与 SFT adapter 的组合方式。

## 15.3 运行 DPO 并诊断训练行为

记录 DPO beta、learning rate、batch/accumulation、序列长度、reference log-prob 缓存、LoRA 支持和 checkpoint。观察 policy/reference log ratio、偏好 margin、loss、生成内容和独立评估，提供用户容器启动命令。

## 15.4 分析偏好噪声和过拟合

复核模型是否学到 rubric 真正要的偏好，还是只学拒绝词、长短、格式、模板或固定表达；对不同 policy track、弱标签、平局和人设/安全冲突切片评估。比较训练 margin 上升与人工判断是否一致。

## 15.5 与 PPO-RLHF 做工程比较

保持 SFT 初始化、偏好来源和评估集一致，比较 PPO-RLHF 的 RM/rollout/critic 复杂度与 DPO 的离线数据需求、显存、训练稳定性和可控性。结论限制在当前任务、规模和接口版本。

