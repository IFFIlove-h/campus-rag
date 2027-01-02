import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage


load_dotenv()

llm = ChatOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    model=os.getenv("LLM_MODEL", "deepseek-chat"),
    temperature=0,
)


@tool
def get_scholarship_deadline() -> str:
    """查询2026年本科生奖学金个人申请截止时间。"""
    return "2026年10月15日24:00"


@tool
def get_gpa_requirement() -> str:
    """查询奖学金对综合测评排名的要求。"""
    return "综合测评排名须位于本专业前30%。"


tools = [get_scholarship_deadline, get_gpa_requirement]
llm_with_tools = llm.bind_tools(tools)

messages = [HumanMessage(content="奖学金申请截止到什么时候？")]

ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

for tool_call in ai_msg.tool_calls:
    selected = {t.name: t for t in tools}[tool_call["name"]]
    result = selected.invoke(tool_call["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

final = llm_with_tools.invoke(messages)
print("最终回答:", final.content)