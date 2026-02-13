import json
import logging
import time
import traceback

import boto3.session as boto3_session
import botocore.config



def extract_xml_tag(generation: str, tag):
    begin = generation.rfind(f"<{tag}>")
    if begin == -1:
        return
    begin = begin + len(f"<{tag}>")
    end = generation.rfind(f"</{tag}>", begin)
    if end == -1:
        return
    value = generation[begin:end].strip()
    return value


def predict_one_eg_mistral(x):
    current_session = boto3_session.Session()
    bedrock = current_session.client(
        service_name="bedrock-runtime",
        region_name="us-west-2",
        endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com",
        config=botocore.config.Config(
            read_timeout=120,
            connect_timeout=120,
            retries={
                "max_attempts": 5,
            },
        ),
    )
    api_template = {
        "modelId": "mistral.mistral-7b-instruct-v0:2",
        "contentType": "application/json",
        "accept": "*/*",
        "body": "",
    }

    body = {"max_tokens": 512, "temperature": 1.0, "top_p": 0.8, "top_k": 10, "prompt": x["prompt_input"]}

    api_template["body"] = json.dumps(body)

    success = False
    response = None
    for i in range(10):
        try:
            response = bedrock.invoke_model(**api_template)
            success = True
            break
        except:
            traceback.print_exc()
            time.sleep(5)

    if success:
        response_body = json.loads(response.get("body").read())
        logging.info(response_body)
        return response_body["outputs"][0]["text"]
    else:
        return ""


def predict_one_eg_claude_haiku(x):
    """
    调用 Claude 3 Haiku 进行推理 (使用 us-west-2 区域)
    """
    current_session = boto3_session.Session()
    bedrock = current_session.client(
        service_name="bedrock-runtime",
        # Haiku 在 us-west-2 (Oregon) 可用性较好，也可改为 us-east-1 或 eu-central-1
        region_name="us-west-2",
        endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com",
        config=botocore.config.Config(
            read_timeout=120,
            connect_timeout=120,
            retries={"max_attempts": 5},
        ),
    )

    api_template = {
        "modelId": HAIKU_MODEL_ID,
        "contentType": "application/json",
        "accept": "*/*",
        "body": "",
    }

    # 构造提示词 (Messages API 格式)
    prompt_text = x["prompt_input"].strip()
    system_prompt = "You are an expert summarizer. Write the summary in <summary> XML tags."

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt_text}]
            }
        ],
        "max_tokens": 512,
        "temperature": 1.0,
        "top_p": 0.8,
    }

    api_template["body"] = json.dumps(body)

    success = False
    response = None
    for _ in range(10):
        try:
            response = bedrock.invoke_model(**api_template)
            success = True
            break
        except:
            traceback.print_exc()
            time.sleep(5) # Haiku 速率限制可能不同，稍微等待重试

    if success:
        response_body = json.loads(response.get("body").read())
        completion_text = ""
        if "content" in response_body and len(response_body["content"]) > 0:
            completion_text = response_body["content"][0].get("text", "")

        summary = extract_xml_tag(completion_text, "summary")
        # 如果没有 xml tag，则返回全文
        result = summary if summary else completion_text
        logging.info(result)
        return result
    else:
        return ""


def predict_one_eg_claude_sonnet4(x):
    """
    调用 Claude Sonnet 4 通过 ARN 进行推理（使用 Messages API）
    """
    current_session = boto3_session.Session()
    bedrock = current_session.client(
        service_name="bedrock-runtime",
        region_name="eu-north-1",  # 客户端区域根据 ARN 所在区域设置
        endpoint_url="https://bedrock-runtime.eu-north-1.amazonaws.com",
        config=botocore.config.Config(
            read_timeout=120,
            connect_timeout=120,
            retries={"max_attempts": 5},
        ),
    )

    # **绕过补丁：将 resourceArn 替换为 modelId 来避免旧 SDK 验证失败**
    api_template = {
        "modelId": SONNET4_ARN,  # <-- 绕过补丁
        "contentType": "application/json",
        "accept": "*/*",
        "body": "",
    }

    # 构造提示词 (Messages API 格式)
    prompt_text = x["prompt_input"].strip()
    system_prompt = "You are an expert summarizer. Write the summary in <summary> XML tags."

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt_text}]
            }
        ],
        "max_tokens": 512,
        "temperature": 1.0,
        "top_p": 0.8,
    }

    api_template["body"] = json.dumps(body)

    success = False
    response = None
    for _ in range(10):
        try:
            response = bedrock.invoke_model(**api_template)
            success = True
            break
        except:
            traceback.print_exc()
            time.sleep(20)

    if success:
        response_body = json.loads(response.get("body").read())
        # Messages API 返回的是 content 数组
        completion_text = ""
        if "content" in response_body and len(response_body["content"]) > 0:
            completion_text = response_body["content"][0].get("text", "")

        summary = extract_xml_tag(completion_text, "summary")
        logging.info(summary or completion_text)
        return summary or completion_text
    else:
        return ""


# --- 在文件顶部或函数上方定义 Llama 3 模型 ID ---
LLAMA3_70B_MODEL_ID = "meta.llama3-70b-instruct-v1:0"


def predict_one_eg_llama(x):
    """
    调用 Llama 3 进行推理 (使用 us-west-2 区域)
    """
    current_session = boto3_session.Session()
    bedrock = current_session.client(
        service_name="bedrock-runtime",
        region_name="us-west-2",
        endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com",
        config=botocore.config.Config(
            read_timeout=120,
            connect_timeout=120,
            retries={
                "max_attempts": 5,
            },
        ),
    )

    api_template = {
        "modelId": LLAMA3_70B_MODEL_ID,
        "contentType": "application/json",
        "accept": "application/json",
        "body": "",
    }

    # 构造 Llama 3 的请求体
    # 注意：Llama 系列在 Bedrock 上使用 max_gen_len
    body = {
        "prompt": x["prompt_input"],
        "max_gen_len": 512,
        "temperature": 0.5,
        "top_p": 0.9,
    }

    api_template["body"] = json.dumps(body)

    success = False
    response = None
    for i in range(10):
        try:
            response = bedrock.invoke_model(**api_template)
            success = True
            break
        except:
            traceback.print_exc()
            time.sleep(5)

    if success:
        response_body = json.loads(response.get("body").read())
        # Llama 3 的生成内容存放在 'generation' 字段中
        result = response_body.get("generation", "").strip()
        logging.info(result)
        return result
    else:
        return ""