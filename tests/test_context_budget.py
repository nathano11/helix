import unittest
from unittest.mock import patch
from qwen_learning.client import LocalClient

class ContextBudgetTests(unittest.TestCase):
    def test_exact_template_tools_and_remaining_tokens(self):
        c=LocalClient()
        messages=[{"role":"user","content":"hello"}]
        schema=[{"type":"function","function":{"name":"test"}}]
        with patch.object(c,"request",side_effect=[{"default_generation_settings":{"n_ctx":32768}},
            {"prompt":"rendered"},{"tokens":[1]*12340},{"choices":[]}]) as request:
            out=c.chat(messages,tools=schema,tool_choice="auto",max_tokens=None)
        self.assertEqual(out["context_budget"]["max_output_tokens"],20396)
        self.assertEqual(request.call_args_list[1].args,("/apply-template",
              {"messages":messages,"tools":schema,"tool_choice":"auto"}))
        self.assertEqual(request.call_args_list[3].args[1]["max_tokens"],20396)

    def test_overfull_prompt_errors_before_generation(self):
        c=LocalClient()
        with patch.object(c,"request",side_effect=[{"default_generation_settings":{"n_ctx":8192}},
             {"prompt":"rendered"},{"tokens":[1]*8150}]) as request:
            with self.assertRaisesRegex(ValueError,"8,150 of the model's 8,192"):
                c.chat([{"role":"user","content":"test"}],max_tokens=None)
        self.assertEqual(request.call_count,3)

