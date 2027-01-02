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
def get_student_schedule(day: str) -> str:
    """查询某天的课表。day 只能是 周一 到 周日。"""
    if day not in ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]:
        raise ValueError(f"非法参数 day={day}")
    return f"{day} 有 2 节课"


tools = [get_student_schedule]
llm_with_tools = llm.bind_tools(tools)

messages = [HumanMessage(content="帮我查一下星期八的课表")]

ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

for tool_call in ai_msg.tool_calls:
    selected = {t.name: t for t in tools}[tool_call["name"]]
    try:
        result = selected.invoke(tool_call["args"])
    except Exception as e:
        result = f"工具调用失败：{type(e).__name__}: {e}。请告知用户参数有误，不要重试。"
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

final = llm_with_tools.invoke(messages)
print("最终回答:", final.content)