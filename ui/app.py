"""Chainlit UI:  chainlit run ui/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chainlit as cl

from src import graph, pipeline


@cl.on_chat_start
async def start():
    await cl.Message(content="Attach one or more PDFs and ask a question. "
                             "Without a PDF, I search arXiv.").send()


@cl.on_message
async def on_message(message: cl.Message):
    files = [(e.name, e.path) for e in message.elements
             if e.path and e.name.lower().endswith(".pdf")]
    question = message.content.strip()
    qdrant = cl.user_session.get("qdrant")
    try:
        if files or (qdrant is None and question):
            async with cl.Step(name="Reading papers"):
                papers = (pipeline.papers_from_uploads(files) if files
                          else await cl.make_async(pipeline.papers_from_arxiv)(question))
                qdrant = await cl.make_async(pipeline.build_index)(papers)
                cl.user_session.set("qdrant", qdrant)
        if not question:
            await cl.Message(content="Ready. What is your question?").send()
            return
        async with cl.Step(name="Drafting and verifying"):
            report = await cl.make_async(graph.answer)(question, qdrant)
        await cl.Message(content=report).send()
    except Exception as exc:
        await cl.Message(content=f"Error: {exc}").send()
