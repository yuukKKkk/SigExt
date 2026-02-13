import argparse
import json
import logging
import os
import pathlib
import time
from collections import defaultdict
from multiprocessing import Pool

import jsonlines
import nltk
import numpy as np
import tqdm
import torch
from nltk.tokenize import word_tokenize
from rouge_score import rouge_scorer

# --- [修改点] 引入语义匹配库 ---
from sentence_transformers import SentenceTransformer, util

from bedrock_utils import predict_one_eg_mistral, predict_one_eg_claude_sonnet4
from prompts import (
    ZS_NAIVE_PROMPT_STR_FOR_MISTRAL,
    ZS_NAIVE_PROMPT_STR_FOR_CLAUDE,
    ZS_KEYWORD_PROMPT_STR_FOR_MISTRAL,
    ZS_KEYWORD_PROMPT_STR_FOR_CLAUDE,
)

ZS_NAIVE_PROMPT_STR = {
    "mistral": ZS_NAIVE_PROMPT_STR_FOR_MISTRAL,
    "claude": ZS_NAIVE_PROMPT_STR_FOR_CLAUDE,
}

ZS_KEYWORD_PROMPT_STR = {
    "mistral": ZS_KEYWORD_PROMPT_STR_FOR_MISTRAL,
    "claude": ZS_KEYWORD_PROMPT_STR_FOR_CLAUDE,
}


def estimate_logits_threshold(dataset_file, percentile_threshold):
    if not os.path.exists(dataset_file):
        logging.warning("validation set not found for logits threshold.")
        return -1

    with jsonlines.open(dataset_file) as f:
        data = list(f)

    if not data or "input_kw_model" not in data[0]:
        logging.warning("input_kw_model not found in the file. Use -1 as threshold.")
        return -1

    logits = []
    for item in data:
        for kw_info_model in item["input_kw_model"]:
            logits.append(kw_info_model["score"])
    return np.percentile(logits, percentile_threshold)


class NaivePrompt(object):
    def __init__(self, model_name, dataset_name, customized_prompt=None):
        self.prompt = customized_prompt or ZS_NAIVE_PROMPT_STR[model_name][dataset_name]

    def __call__(self, example):
        return self.prompt.replace("<text>", example["trunc_input"])


# --- [修改点] 核心语义去重逻辑，替代原本的 remove_duplicate_top_k ---
def remove_semantic_duplicates(candidates, top_k, semantic_model, threshold=0.75):
    """
    使用与训练脚本相同的模型进行语义去重，确保提示词中的关键词信息量最大化
    """
    if not candidates:
        return []

    # 按照模型分数降序排列
    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)

    selected_indices = []
    phrases = [c["phrase"] for c in candidates]

    # 将所有候选词编码为向量
    embeddings = semantic_model.encode(phrases, convert_to_tensor=True)

    for i in range(len(candidates)):
        if len(selected_indices) >= top_k:
            break

        is_duplicate = False
        for already_selected_idx in selected_indices:
            # 计算当前词与已选词的余弦相似度
            sim = util.cos_sim(embeddings[i], embeddings[already_selected_idx])
            if sim.item() >= threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            selected_indices.append(i)

    return [candidates[idx] for idx in selected_indices]


class SegExtTopK(object):
    def __init__(
            self,
            model_name,
            dataset_name,
            top_k,
            deduplicate=True,
            logits_threshold=-1,
            use_rank=False,
            customized_prompt=None,
    ):
        self.prompt = customized_prompt or ZS_KEYWORD_PROMPT_STR[model_name][dataset_name]
        self.top_k = top_k
        self.deduplicate = deduplicate
        self.logits_threshold = logits_threshold
        self.use_rank = use_rank
        # --- [修改点] 初始化语义模型 ---
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')

    def __call__(self, example):
        if self.use_rank:
            selected_keywords = sorted(example["trunc_input_phrases"], key=lambda x: x["rank"])
            for i in range(len(selected_keywords)):
                selected_keywords[i]["score"] = i
        else:
            candidates = []
            for kw_info in sorted(example["input_kw_model"], key=lambda x: x["score"], reverse=True):
                if kw_info["score"] < self.logits_threshold:
                    break
                kw = example["trunc_input_phrases"][kw_info["kw_index"]]
                kw["score"] = kw_info["score"]
                candidates.append(kw)

            if self.deduplicate:
                # --- [修改点] 调用语义去重 ---
                selected_keywords = remove_semantic_duplicates(
                    candidates,
                    self.top_k,
                    self.semantic_model,
                    threshold=0.75  # 与训练时的语义阈值保持一致或略高
                )
            else:
                selected_keywords = candidates[: self.top_k]

        formatted_keywords = "; ".join([item["phrase"] for item in selected_keywords]) + "."
        return self.prompt.replace("<text>", example["trunc_input"]).replace("<keywords>", formatted_keywords)


def get_prompt_fn(model_name, dataset, kw_strategy, kw_model_top_k, logits_threshold):
    if kw_strategy == "disable":
        return NaivePrompt(model_name, dataset)
    elif kw_strategy == "sigext_topk":
        return SegExtTopK(model_name, dataset, top_k=kw_model_top_k, logits_threshold=logits_threshold)
    else:
        raise RuntimeError("unknown kw strategy.")


def postprocess_text(preds, labels):
    preds = [pred.strip() for pred in preds]
    labels = [label.strip() for label in labels]
    preds = ["\n".join(nltk.sent_tokenize(pred)) for pred in preds]
    labels = ["\n".join(nltk.sent_tokenize(label)) for label in labels]
    return preds, labels


def compute_rouge_score(inference_data, preds):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)
    labels = [item["raw_output"] for item in inference_data]
    decoded_preds, decoded_labels = postprocess_text(preds, labels)

    result_element = defaultdict(list)
    for pred, label in zip(decoded_preds, decoded_labels):
        score = scorer.score(target=label, prediction=pred)
        for metric_name, value in score.items():
            result_element[f"{metric_name}p"].append(value.precision)
            result_element[f"{metric_name}r"].append(value.recall)
            result_element[f"{metric_name}f"].append(value.fmeasure)

    result = {k: round(np.mean(v) * 100, 4) for k, v in result_element.items()}
    prediction_lens = [len(word_tokenize(pred)) for pred in preds]
    result["gen_len"] = np.mean(prediction_lens)
    return result


def run_inference(model_name, kw_strategy, kw_model_top_k, dataset, dataset_dir, output_dir, inference_on_split="test"):
    dataset_dir = pathlib.Path(dataset_dir)
    logits_threshold = estimate_logits_threshold(str(dataset_dir.joinpath("validation.jsonl")), 75)
    logging.info(f"logits threshold is {logits_threshold}")

    if model_name == "mistral":
        predict_one_eg_fn = predict_one_eg_mistral
    elif model_name == "claude":
        predict_one_eg_fn = predict_one_eg_claude_sonnet4
    else:
        raise ValueError(f"invalid model name {model_name}")

    prompting_fn = get_prompt_fn(model_name, dataset, kw_strategy, kw_model_top_k, logits_threshold)

    dataset_filename = str(dataset_dir.joinpath(f"{inference_on_split}.jsonl"))
    with jsonlines.open(dataset_filename) as f:
        inference_data = list(f)

    # 1) Build prompts
    logging.info("Building prompts with semantic logic...")
    for item in tqdm.tqdm(inference_data, desc="Prompting"):
        item["prompt_input"] = prompting_fn(item)

    # 2) Run inference
    logging.info(f"Running LLM inference via {model_name}...")
    all_res = [predict_one_eg_fn(item) for item in tqdm.tqdm(inference_data, desc="Inference")]

    output_path = pathlib.Path(output_dir).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)

    with jsonlines.open(output_path / f"{inference_on_split}_dataset.jsonl", "w") as f:
        f.write_all(inference_data)

    with open(output_path / f"{inference_on_split}_predictions.json", "w") as f:
        json.dump(all_res, f, indent=2)

    test_metrics = compute_rouge_score(inference_data, all_res)
    with open(output_path / f"{inference_on_split}_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    logging.info(f"Inference metrics: {test_metrics}")


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="mistral", choices=["claude", "mistral"], help="llm name")
    parser.add_argument("--kw_strategy", choices=["disable", "sigext_topk"], help="keyword strategy.")
    parser.add_argument("--kw_model_top_k", default=20, type=int, help="keyword strategy.")
    parser.add_argument("--dataset", required=True, choices=["arxiv", "pubmed", "cnn", "samsum", "meetingbank"])
    parser.add_argument("--dataset_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--inference_on_split", default="test", type=str)

    args = parser.parse_args()
    run_inference(**vars(args))


if __name__ == "__main__":
    main()