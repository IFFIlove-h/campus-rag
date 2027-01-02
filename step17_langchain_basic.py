import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


load_dotenv()


class AnswerSchema(BaseModel):
    answer: str = Field(description="回答内容")
    used_sources: list[int] = Field(description="引用的资料编号列表")


prompt = ChatPromptTemplate.from_messages([
    ("system", "你只输出合法 JSON，不要 markdown 代码块，不要解释。"),
    ("user", "问题：{question}\n资料：{context}\n请输出 JSON，包含 answer 和 used_sources。")
])

parser = JsonOutputParser(pydantic_object=AnswerSchema)

rendered = prompt.format_messages(
    question="申请截止时间是什么时候？",
    context="[资料1] 申请截止时间为2026年10月15日24:00。"
)

print("渲染后的 prompt：")
for m in rendered:
    print(m.type, ":", m.content)

llm = ChatOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    model=os.getenv("LLM_MODEL", "deepseek-chat"),
    temperature=0,
)

chain = prompt | llm | parser

result = chain.invoke({
    "question": "申请截止时间是什么时候？",
    "context": "[资料1] 申请截止时间为2026年10月15日24:00。"
})

print("解析结果:", result)
print("answer:", result.get("answer"))
print("used_sources:", result.get("used_sources"))