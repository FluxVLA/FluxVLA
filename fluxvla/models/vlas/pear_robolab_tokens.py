"""Token-in/token-out PEAR rollout for the RoboLab evaluation recipe."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from PIL import Image

from .pear_protocol import (JSON_BLOCK_PATTERN, InvalidPearActionError,
                            format_pear_turn_text, validate_pear_action)

TOOL_NAME = 'pear.envs.robolab.env.RoboLabEnv'


class PearRoboLabTokenRuntime:
    """Use the pinned PEAR evaluation replica and verl's prompt builder."""

    @staticmethod
    def check_identity(identity, model_path, max_model_len):
        expected = str(Path(model_path).expanduser().resolve(strict=True))
        if (identity.get('model') != expected
                or identity.get('load_format') != 'auto'
                or identity.get('max_model_len') != max_model_len):
            raise RuntimeError(
                f'Unexpected PEAR rollout for {expected}: {identity}')

    def __init__(self, *, tokenizer_path, ray_address, ray_namespace,
                 actor_name, timeout_s, max_model_len):
        if not all((tokenizer_path, ray_address, ray_namespace, actor_name)):
            raise ValueError(
                'Official PEAR RoboLab rollout requires PEAR_TOKENIZER_PATH, '
                'PEAR_RAY_ADDRESS, PEAR_RAY_NAMESPACE and PEAR_ROLLOUT_ACTOR')
        import ray
        from transformers import AutoConfig
        from verl.utils.tokenizer import hf_processor, hf_tokenizer
        from verl.utils.tokenizer.continuous_token_wiring import \
            create_continuous_token_builder

        ray.init(address=ray_address, namespace=ray_namespace)
        self._actor = ray.get_actor(actor_name, namespace=ray_namespace)
        identity = ray.get(
            self._actor.pear_identity.remote(), timeout=timeout_s)
        self.check_identity(identity, tokenizer_path, max_model_len)
        self.tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=True)
        processor = hf_processor(tokenizer_path, trust_remote_code=True)
        model_type = AutoConfig.from_pretrained(
            tokenizer_path, trust_remote_code=True).model_type
        self.builder = create_continuous_token_builder(
            self.tokenizer,
            hf_model_type=model_type,
            processor=processor,
            chat_template_kwargs={'enable_thinking': True})
        if not self.builder.supports_multimodal():
            raise ValueError('PEAR requires the released multimodal processor')
        self._ray = ray
        self._timeout_s = timeout_s

    def generate(self, prompt_ids, images, sampling_params):
        response = self._actor.generate.remote(
            prompt_ids=prompt_ids,
            image_data=images,
            sampling_params=sampling_params,
            request_id=uuid4().hex)
        try:
            output = self._ray.get(response, timeout=self._timeout_s)
        except self._ray.exceptions.GetTimeoutError as exc:
            self._ray.cancel(response)
            raise TimeoutError('PEAR rollout replica timed out') from exc
        if output.stop_reason not in ('completed', 'length'):
            raise RuntimeError(
                f'PEAR rollout ended with {output.stop_reason!r}')
        return list(output.token_ids), output.stop_reason


@dataclass
class PearRoboLabTokenSession:
    """Keep generated tokens and ordered frames for one RoboLab episode."""

    system_prompt: str
    messages: list = field(default_factory=list)
    images: list = field(default_factory=list)
    prompt_ids: list = field(default_factory=list)
    initial_prompt_length: int = 0

    def build_input(self, builder, state, views, camera_names, max_prompt):
        content = [{
            'type': 'text',
            'text': format_pear_turn_text(state, len(views))
        }]
        frames = [Image.fromarray(view) for view in views]
        for name, frame in zip(camera_names, frames, strict=True):
            content.extend([{
                'type': 'text',
                'text': f'[{name}]'
            }, {
                'type': 'image',
                'image': frame
            }])
        message = {'role': 'user', 'content': content}
        if not self.messages:
            messages = [{
                'role': 'system',
                'content': self.system_prompt
            }, message]
            prompt_ids = builder.build_initial_tokens(
                messages, tools=[], images=frames)
            if len(prompt_ids) > max_prompt:
                raise ValueError('PEAR initial prompt exceeds max_prompt')
            if TOOL_NAME in self.system_prompt:
                raise ValueError('PEAR prompt includes a tool name')
            self.initial_prompt_length = len(prompt_ids)
        else:
            messages = [*self.messages, message]
            merged = builder.merge_context_tokens(
                self.messages, messages, self.prompt_ids, tools=[])
            prompt_ids = merged.token_ids
        self.prompt_ids = prompt_ids
        self.messages = messages
        self.images.extend(frames)

    def remaining(self, response_budget):
        # The official response mask covers new observation tokens as well
        # as the raw tokens sampled for assistant replies.
        return response_budget - (
            len(self.prompt_ids) - self.initial_prompt_length)

    def accept_response(self, builder, tokenizer, response_ids, schema):
        text = tokenizer.decode(response_ids)
        answer = text.rpartition('</think>')[2]
        if '<think>' in answer:
            raise InvalidPearActionError('Unclosed PEAR reasoning block')
        blocks = JSON_BLOCK_PATTERN.findall(answer)
        if not blocks:
            raise InvalidPearActionError('PEAR response has no JSON block')
        try:
            action = json.loads(blocks[-1])
        except json.JSONDecodeError as exc:
            raise InvalidPearActionError(
                'PEAR response has invalid JSON') from exc
        action = validate_pear_action(action, schema)
        self.prompt_ids = builder.merge_assistant_tokens(
            self.prompt_ids, response_ids).token_ids
        self.messages.append({
            'role':
            'assistant',
            'content':
            text,
            'tool_calls': [{
                'type': 'function',
                'function': {
                    'name': TOOL_NAME,
                    'arguments': action
                },
            }],
        })
        return action
