## 待校验的问答对

**主题类别**: {problem_topic}

**新问题**:
{new_problem}

**新答案**: {new_answer}

## 参考信息（来自前序步骤的条件搜集结果）

以下是之前步骤中搜集到的条件信息和来源 URL，仅供参考，**不能作为校验的唯一依据**：

{conditions_reference}

## 你的任务

### 第一步：拆解问题条件
仔细阅读"新问题"，将其拆解为独立的事实性条件。每个条件应该是一个可以独立验证的陈述。

### 第二步：逐条校验
对每一个条件，执行以下校验流程：
1. 先使用 search 工具搜索相关信息（不要只搜索 source URL 中的内容）
2. 访问多个独立来源，确认答案是否满足该条件
3. 如果参考信息中有 source URL，也可以 visit 验证，但必须与其他独立来源交叉确认
4. 判断校验结果：
   - **通过**：至少有2个独立来源确认，且无冲突信息
   - **不通过**：信息冲突、来源不权威、无法确认、或事实明确不符

### 第三步：汇总结论
综合所有条件的校验结果，给出整体判定。只有**全部条件都通过**时，整体才算通过。

## 输出要求

**重要：你必须使用下面的标记包裹最终JSON结果，否则系统无法识别你的输出。**

当你完成所有校验后，请用 `<<<JSON_START>>>` 和 `<<<JSON_END>>>` 将结果包在中间：

<<<JSON_START>>>
{{
  "verified": true或false,
  "conditions_detail": [
    {{
      "condition": "条件描述",
      "verified": true,
      "evidence": "支持该条件成立的证据摘要",
      "evidence_urls": ["校验来源URL1", "校验来源URL2"]
    }},
    {{
      "condition": "条件描述",
      "verified": false,
      "reason": "校验不通过的具体原因（如：信息冲突、来源不权威、事实不符等）",
      "conflicting_urls": ["发现冲突信息的URL"]
    }}
  ]
}}
<<<JSON_END>>>

请确保：
- 每个条件都有校验结果，不要遗漏
- 通过的条件提供 evidence 和 evidence_urls
- 不通过的条件提供 reason 和 conflicting_urls
- verified 字段为 true 当且仅当所有条件都通过
