import asyncio
import importlib.util
import sys
import types
import uuid
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def plugin_module():
    class FakeFunctionTool:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeStar:
        def __init__(self, context):
            self.context = context

    def hook_decorator(**kwargs):
        return lambda handler: handler

    def register(*args, **kwargs):
        return lambda cls: cls

    fake_logger = types.SimpleNamespace(debug=lambda *args, **kwargs: None)
    fake_api = types.ModuleType("astrbot.api")
    fake_api.FunctionTool = FakeFunctionTool
    fake_api.logger = fake_logger

    fake_event = types.ModuleType("astrbot.api.event")
    fake_event.AstrMessageEvent = object
    fake_event.filter = types.SimpleNamespace(
        on_llm_request=hook_decorator,
        on_llm_tool_respond=hook_decorator,
    )

    fake_provider = types.ModuleType("astrbot.api.provider")
    fake_provider.ProviderRequest = object

    fake_star_module = types.ModuleType("astrbot.api.star")
    fake_star_module.Context = object
    fake_star_module.Star = FakeStar
    fake_star_module.register = register

    modules = {
        "astrbot": types.ModuleType("astrbot"),
        "astrbot.api": fake_api,
        "astrbot.api.event": fake_event,
        "astrbot.api.provider": fake_provider,
        "astrbot.api.star": fake_star_module,
    }
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)

    source = Path(__file__).resolve().parents[1] / "main.py"
    module_name = f"attention_director_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    yield module

    sys.modules.pop(module_name, None)
    for name, old_module in previous.items():
        if old_module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old_module


class FakeToolSet:
    def __init__(self, tools):
        self.tools = list(tools)

    def add_tool(self, tool):
        self.tools.append(tool)


class FakeTool:
    def __init__(self, name, description):
        self.name = name
        self.description = description


class FakeEvent:
    unified_msg_origin = "test-session"
    message_str = "查一下今天上海的天气"

    def __init__(self):
        self.extras = {}

    def get_extra(self, key, default=None):
        return self.extras.get(key, default)

    def set_extra(self, key, value):
        self.extras[key] = value


class FakeContext:
    def get_using_provider(self, umo=None):
        return None


class FakeRequest:
    def __init__(self, tools, model="deepseek-chat"):
        self.model = model
        self.prompt = "查一下今天上海的天气"
        self.system_prompt = "原有系统提示"
        self.func_tool = FakeToolSet(tools)


def test_tokenizer_handles_chinese_phrases(plugin_module):
    tokens = plugin_module._tokenize("查询上海天气")
    assert "上海" in tokens
    assert "天气" in tokens


def test_profile_keywords_raise_relevant_tool_priority(plugin_module):
    plugin = plugin_module.AttentionDirectorPlugin(
        FakeContext(),
        {
            "tool_profiles_json": (
                '{"weather": {"weight": 0.3, "keywords": ["天气"]}, '
                '"calendar": {"weight": 0.3, "keywords": ["日历"]}}'
            )
        },
    )
    weather = FakeTool("weather", "查询当前天气")
    calendar = FakeTool("calendar", "读取日历安排")
    weather_score = plugin._score_tool("查一下今天上海的天气", weather)
    calendar_score = plugin._score_tool("查一下今天上海的天气", calendar)
    assert weather_score["score"] > calendar_score["score"]


def test_request_injects_policy_and_checkpoint_tool(plugin_module):
    plugin = plugin_module.AttentionDirectorPlugin(FakeContext(), {})
    event = FakeEvent()
    request = FakeRequest([FakeTool("weather", "查询当前天气")])

    asyncio.run(plugin.inject_attention_policy(event, request))

    assert "Attention Director" in request.system_prompt
    assert "weather" in request.system_prompt
    assert any(
        tool.name == plugin_module.CHECKPOINT_TOOL_NAME
        for tool in request.func_tool.tools
    )


def test_checkpoint_returns_recalibration_after_tool_result(plugin_module):
    plugin = plugin_module.AttentionDirectorPlugin(FakeContext(), {})
    event = FakeEvent()
    event.set_extra(
        plugin_module.STATE_KEY,
        {
            "tool_results": [
                {
                    "name": "weather",
                    "weight": 0.8,
                    "relevance": 0.9,
                    "score": 0.83,
                    "result_chars": 120,
                }
            ],
            "checkpoint_cursor": 0,
            "checkpoint_calls": 0,
        },
    )

    result = asyncio.run(plugin._run_attention_checkpoint(event))

    assert "Attention checkpoint" in result
    assert "weather" in result
    assert "外部资料" in result
