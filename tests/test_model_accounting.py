"""Verify request accounting and caching with local API stubs."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from icv_nav.llm import OpenAICompatibleVLM, ModelBudgetExceeded, VLMError
from icv_nav.planner import RoutePlanner


def model_mock(text='{}', limit=2):
    model=OpenAICompatibleVLM.__new__(OpenAICompatibleVLM)
    model.model='TEST-STUB-NO-API'
    model.attempts=model.calls=model.prompt_tokens=model.completion_tokens=0
    model.max_requests=limit
    model.events=[]
    model.client=Mock()
    model.client.chat.completions.create.return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=100,completion_tokens=10))
    return model


class AccountingTests(unittest.TestCase):
    def test_budget_counts_failed_attempt_and_has_no_extra_request(self):
        model=model_mock(limit=1)
        model.client.chat.completions.create.side_effect=TimeoutError('test-only')
        with self.assertRaises(VLMError): model.ask_json('test',purpose='visual_decision')
        with self.assertRaises(ModelBudgetExceeded): model.ask_json('test')
        self.assertEqual(model.attempts,1)
        self.assertEqual(model.calls,0)
        self.assertEqual(model.client.chat.completions.create.call_count,1)
        self.assertEqual(model.events[0]['status'],'api_error')

    def test_invalid_json_keeps_reported_tokens_and_request_count(self):
        model=model_mock(text='bad json')
        with self.assertRaises(VLMError): model.ask_json('test')
        self.assertEqual(model.calls,1)
        self.assertEqual(model.prompt_tokens,100)
        self.assertEqual(model.events[0]['status'],'invalid_json')

    def test_text_plan_cache_does_not_reuse_different_instruction_or_model(self):
        text='{"subgoals":[{"label":"treetop","goal_type":"above_object","clearance_m":5}]}'
        model=model_mock(text,10)
        with tempfile.TemporaryDirectory() as folder:
            planner=RoutePlanner(model,cache_dir=folder)
            goals,usage=planner.decompose('Fly 5 m above the treetop')
            self.assertEqual(goals[0].clearance_m,5)
            _,usage=planner.decompose('Fly 5 m above the treetop')
            self.assertTrue(usage['cache_hit'])
            self.assertEqual(model.attempts,1)
            planner.decompose('Fly 5 m above the second tree')
            self.assertEqual(model.attempts,2)
            model.model='TEST-OTHER-MODEL'
            planner.decompose('Fly 5 m above the treetop')
            self.assertEqual(model.attempts,3)

    def test_missing_goal_type_is_rejected_instead_of_assumed_visual(self):
        model=model_mock('{"subgoals":[{"label":"5 m above the treetop","clearance_m":5}]}')
        planner=RoutePlanner(model)
        with self.assertRaisesRegex(ValueError,'missing goal_type'):
            planner.decompose('Fly 5 m above the treetop')


if __name__=='__main__': unittest.main()
