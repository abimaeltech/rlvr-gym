"""Policy, tokenizer, action mask, and built-in task suite tests."""

import torch

from rlvr_gym.benchmark import run_benchmark
from rlvr_gym.grpo.policy import AutoregressivePolicy, pad_prompts
from rlvr_gym.grpo.tasks import build_tokenizer, negative_cases, tasks_for
from rlvr_gym.grpo.tokenizer import Tokenizer, banned_token_ids, legal_completion_ids
from rlvr_gym.scoring import make_verifier, score_task


def test_tokenizer_round_trips_train_prompts_and_code_references():
    for domain in ("math", "json", "code"):
        tasks = tasks_for(domain, "train")
        tokenizer = build_tokenizer(domain, tasks)
        for task in tasks:
            assert tokenizer.decode(tokenizer.encode(task.prompt)) == task.prompt
            if domain == "code":
                ids = tokenizer.encode(task.reference)
                assert ids == [tokenizer.token_to_id[task.reference]]
                assert tokenizer.decode(ids) == task.reference


def test_action_mask_keeps_only_parseable_answers():
    math_tok = build_tokenizer("math", tasks_for("math", "train"))
    legal = [math_tok.id_to_token[index] for index in legal_completion_ids(math_tok, "math")]
    assert set(legal) == {str(i) for i in range(10)}
    banned = set(banned_token_ids(math_tok, "math"))
    assert math_tok.token_to_id["+"] in banned
    assert math_tok.pad_id in banned

    json_tok = build_tokenizer("json", tasks_for("json", "train"))
    json_legal = {json_tok.id_to_token[index] for index in legal_completion_ids(json_tok, "json")}
    assert "true" in json_legal
    assert "4" in json_legal
    assert "int" not in json_legal

    code_tok = build_tokenizer("code", tasks_for("code", "train"))
    for index in legal_completion_ids(code_tok, "code"):
        assert code_tok.id_to_token[index].startswith("def ")


def test_policy_logprobs_match_log_softmax_and_generation_shape():
    torch.manual_seed(0)
    policy = AutoregressivePolicy(20, d_model=32, n_layers=1, n_heads=4, max_seq=32)
    ids = torch.randint(0, 20, (2, 6))
    mask = torch.ones_like(ids, dtype=torch.float32)
    logp = policy.completion_logprobs(ids, mask, prompt_width=4)
    logits = policy.forward(ids[:, :-1], mask[:, :-1])
    manual = torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    assert logp.shape == (2, 2)
    assert torch.allclose(logp, manual[:, 3:])

    prompt, prompt_mask = pad_prompts([[1, 2, 3], [4]], pad_id=0)
    generator = torch.Generator().manual_seed(1)
    out, out_mask = policy.generate(prompt, prompt_mask, 3, generator=generator)
    assert out.shape == (2, prompt.shape[1] + 3)
    assert torch.all(out_mask[:, -3:] == 1)


def test_generation_respects_banned_tokens_and_is_deterministic():
    torch.manual_seed(0)
    policy = AutoregressivePolicy(12, d_model=32, n_layers=1, n_heads=4, max_seq=16)
    prompt = torch.tensor([[1, 2]])
    mask = torch.ones_like(prompt, dtype=torch.float32)
    banned = [index for index in range(12) if index != 3]
    generator = torch.Generator().manual_seed(2)
    first, _ = policy.generate(prompt, mask, 4, banned_ids=banned, generator=generator)
    generator.manual_seed(2)
    second, _ = policy.generate(prompt, mask, 4, banned_ids=banned, generator=generator)
    assert torch.equal(first, second)
    assert torch.all(first[:, 2:] == 3)


def test_greedy_is_stable_for_a_fixed_prompt():
    torch.manual_seed(0)
    policy = AutoregressivePolicy(10, d_model=32, n_layers=1, n_heads=4)
    prompt = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(prompt, dtype=torch.float32)
    left, _ = policy.generate(prompt, mask, 2, greedy=True)
    right, _ = policy.generate(prompt, mask, 2, greedy=True)
    assert torch.equal(left, right)


def test_unknown_character_and_empty_encode():
    tokenizer = Tokenizer(["ab", "a"])
    assert tokenizer.decode(tokenizer.encode("ab")) == "ab"
    assert tokenizer.encode("ab") == [tokenizer.token_to_id["ab"]]
    assert tokenizer.encode("z") == [tokenizer.unk_id]
    try:
        tokenizer.encode("")
    except ValueError:
        return
    raise AssertionError("empty encode should fail")


def test_reference_suite_passes_and_negatives_do_not():
    for domain in ("math", "json", "code"):
        verifier = make_verifier(domain)
        for task in tasks_for(domain, "all"):
            result = score_task(task, task.reference, verifier)
            assert result.passed, (domain, task.id, result.details)
        for task, response in negative_cases(domain):
            result = score_task(task, response, verifier)
            assert result.passed is False, (domain, task.id)


def test_benchmark_reports_perfect_gold_and_failed_negatives():
    report = run_benchmark("all")
    assert {row["domain"] for row in report["domains"]} == {"math", "json", "code"}
    for row in report["domains"]:
        assert row["gold_pass_rate"] == 1.0
        assert row["negative_pass_rate"] == 0.0
        assert row["time_s"] >= 0.0
        assert row["negative_reward_mean"] > 0.0
    assert report["time_s"] >= 0.0
