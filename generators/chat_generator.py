"""Unconstrained greedy decoding with ChopChop's chat prompt, with or without thinking.

The control for two questions:
  * is the Qwen2.5 / Qwen3.5 gap still there when both get a chat prompt (`unconstrained` gives
    both the raw MultiPL-E prompt, which neither was tuned for), and does thinking help Qwen3.5;
  * how much of ChopChop's result comes from its prompt rather than from its constraint.

The prompt is exactly ChopChop's (generators/javascript_chopchop.py, chopchop_generator.py
_tokenize_prompt): system JS_CONTEXT, user build_js_prompt(raw prompt), and the assistant turn
seeded with the function signature, extract_js_prefix(raw prompt). The model writes ' { body }'.
The text is cut where the function's braces close and turned into a completion the way
ChopchopGenerator.finish_output does it, so the two modes' completions are directly comparable.

think=True (models whose chat template has a thinking switch, i.e. Qwen3.5): the thinking block is
left open and the model thinks first, for at most `think_cap` tokens. If it reaches the cap, or
ends its turn while still thinking, the block is closed by force with '\n</think>'. Then come
'\n\n' and the same signature seed -- the template's own layout after a thinking block -- and the
code is written exactly as with think=False. Decoding is greedy in both stages.
"""
import torch
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from .base import BaseGenerator
from .hf_generator import HFGenerator
from .javascript_chopchop import JS_CONTEXT, build_js_prompt, extract_js_prefix


def function_end(text: str):
    """Index just past the '}' that closes the first '{' in `text` (braces inside strings and
    comments do not count), or None if the function is not closed yet."""
    if '{' not in text:
        return None
    start = text.index('{')
    for i in range(start, len(text)):
        if text[i] == '}' and HFGenerator._brace_depth(text[:i + 1]) <= 0:
            return i + 1
    return None


class _StopWhenClosed(StoppingCriteria):
    """Stop once the seeded function is closed. Only saves time: the text is cut there anyway."""
    def __init__(self, tokenizer, input_len, seed):
        self.tokenizer, self.input_len, self.seed = tokenizer, input_len, seed

    def __call__(self, input_ids, scores, **kwargs):
        text = self.seed + self.tokenizer.decode(input_ids[0][self.input_len:], skip_special_tokens=True)
        return torch.full((input_ids.shape[0],), function_end(text) is not None, dtype=torch.bool,
                          device=input_ids.device)


class ChatGenerator(HFGenerator):
    def __init__(self, model_name: str, think: bool = False, think_cap: int = 4096, **kwargs):
        if think:     # refuse a model without thinking before loading it
            self._thinking_end(AutoTokenizer.from_pretrained(model_name, trust_remote_code=True), model_name)
        super().__init__(model_name, **kwargs)
        self._setup(think, think_cap, model_name)

    def _setup(self, think, think_cap, model_name=''):
        """Everything but the model: the thinking switch and the tokens that end a turn."""
        tok = self.tokenizer
        self.think, self.think_cap = think, think_cap
        if think:
            self.think_end = self._thinking_end(tok, model_name)
        self.end_ids = [i for i in {tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id,
                                    tok.convert_tokens_to_ids('<|endoftext|>')}
                        if isinstance(i, int) and i >= 0]

    @staticmethod
    def _thinking_end(tok, model_name):
        """The </think> token id, or ValueError if the chat template has no thinking switch."""
        probe = [{'role': 'user', 'content': 'x'}]
        opened = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        closed = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if not opened.endswith('<think>\n') or opened == closed:
            raise ValueError(f'{model_name}: the chat template has no thinking mode')
        ids = tok.encode('</think>', add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f'{model_name}: </think> is not a single token')
        return ids[0]

    def _ids(self, text):
        return torch.tensor([self.tokenizer.encode(text, add_special_tokens=False)], dtype=torch.long)

    def _greedy(self, input_ids, max_new_tokens, eos, stopping=None):
        input_ids = input_ids.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                repetition_penalty=None, eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id,
                stopping_criteria=stopping)
        return out[0, input_ids.shape[1]:].cpu()

    def generate(self, prompt: str, stop_tokens=None, **kwargs) -> str:
        tok = self.tokenizer
        seed = extract_js_prefix(prompt)
        messages = [{'role': 'system', 'content': JS_CONTEXT},
                    {'role': 'user', 'content': build_js_prompt(prompt)}]
        head = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=self.think)
        ids = self._ids(head)
        stats = {}
        if self.think:
            thought = self._greedy(ids, self.think_cap, [self.think_end] + self.end_ids)
            stats['think_tokens'] = int(thought.shape[0])
            stats['think_closed'] = bool(thought.shape[0]) and int(thought[-1]) == self.think_end
            if not stats['think_closed']:
                stats['think_ended_turn'] = bool(thought.shape[0]) and int(thought[-1]) in self.end_ids
                if stats['think_ended_turn']:
                    thought = thought[:-1]
                thought = torch.cat([thought, self._ids('\n</think>')[0]])
            stats['thinking'] = tok.decode(thought, skip_special_tokens=False)
            ids = torch.cat([ids, thought.unsqueeze(0), self._ids('\n\n')], dim=1)
        ids = torch.cat([ids, self._ids(seed)], dim=1)
        new = self._greedy(ids, kwargs.get('max_new_tokens'), self.end_ids,
                           StoppingCriteriaList([_StopWhenClosed(tok, ids.shape[1], seed)]))
        text = seed + tok.decode(new, skip_special_tokens=True)
        end = function_end(text)
        stats.update(tokens=int(new.shape[0]), function_closed=end is not None, seed=seed)
        self.last_stats = stats
        return self.finish_output(text[:end] if end else text, seed, stop_tokens)

    @staticmethod
    def finish_output(output: str, fixed_prefix: str, stop_tokens) -> str:
        """Same as ChopchopGenerator.finish_output (not imported: that module loads ChopChop's runner)."""
        if fixed_prefix and output.startswith(fixed_prefix):
            output = output[len(fixed_prefix):].lstrip()
            if output.startswith("{"):
                output = output[1:]
        return BaseGenerator._post_process_stop(None, output, stop_tokens)
