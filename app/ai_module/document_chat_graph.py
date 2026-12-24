"""LangGraph workflow for answering questions about session documents."""

import asyncio
from typing import Literal, TypedDict

from fastapi.concurrency import run_in_threadpool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from structlog import get_logger

from app.ai_module.document_chat import DocumentChatService
from app.ai_module.retrieval import IndexService
from app.utils.custom_logger import LOGGER_NAME

logger = get_logger(LOGGER_NAME)


class ChatInput(TypedDict):
    """Input state for the document-chat graph."""
    session_id: str
    user: str
    question: str
    history: list[dict]
    top_k: int


class ChatState(ChatInput):
    """Query, history, retrieved passages, and response carried through the graph."""
    query: str
    hits: list[dict]
    answer: str
    cited_hits: list[dict]


def build_document_chat_graph(chat: DocumentChatService, index: IndexService):
    """Build the retrieval and answering graph for a document conversation."""

    def rewrite_query(state: ChatState) -> dict:
        """Rewrites query."""
        if state["history"]:
            logger.info("document_chat_rewrite", message="Using chat history to prepare the document search.")
        return {"query": chat.rewrite_query(state["question"], state["history"])}

    def retrieve(state: ChatState) -> dict:
        """Searches the active index for passages related to the rewritten question."""
        logger.info("document_chat_search", message="Searching the document index.", top_k=state["top_k"])
        hits = index.search(
            state["session_id"], state["user"], state["query"], k=state["top_k"]
        )
        logger.info("document_chat_search_finished", message="Document search finished.", matching_chunks=len(hits))
        return {"hits": hits}

    def next_step(state: ChatState) -> Literal["retrieve_original", "answer"]:
        """Chooses whether to answer or retry retrieval with the original question."""
        if not state["hits"] and state["query"] != state["question"]:
            return "retrieve_original"
        return "answer"

    def retrieve_original(state: ChatState) -> dict:
        """Retries the search with the user's original question."""
        logger.info(
            "document_chat_search_retry",
            message="The rewritten query found no matches. Searching again with the original question.",
        )
        return retrieve({**state, "query": state["question"]})

    def answer(state: ChatState) -> dict:
        """Generates an answer from retrieved passages or returns the no-evidence response."""
        message = (
            "Generating an answer from the matching document chunks."
            if state["hits"] else "No matching chunks were found. Returning the no-evidence reply."
        )
        logger.info("document_chat_answer", message=message)
        reply, cited_hits = chat.answer(state["question"], state["hits"], state["history"])
        return {"answer": reply, "cited_hits": cited_hits}

    workflow = StateGraph(ChatState, input_schema=ChatInput)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("retrieve_original", retrieve_original)
    workflow.add_node("answer", answer)
    workflow.add_edge(START, "rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_conditional_edges("retrieve", next_step)
    workflow.add_edge("retrieve_original", "answer")
    workflow.add_edge("answer", END)
    return workflow.compile()


def build_document_chat_stream_graph(chat: DocumentChatService, index: IndexService):
    """Builds an async graph that streams final-answer tokens and workflow status."""

    async def rewrite_query(state: ChatState) -> dict:
        writer = get_stream_writer()
        writer({"type": "status", "stage": "understanding", "text": "Understanding your question..."})
        query = await run_in_threadpool(chat.rewrite_query, state["question"], state["history"])
        return {"query": query}

    def next_step(state: ChatState) -> Literal["retrieve_original", "answer"]:
        """Chooses whether to answer or retry retrieval with the original question."""
        if not state["hits"] and state["query"] != state["question"]:
            return "retrieve_original"
        return "answer"

    async def retrieve(state: ChatState) -> dict:
        writer = get_stream_writer()
        writer({"type": "status", "stage": "searching", "text": "Searching documents..."})
        loop = asyncio.get_running_loop()
        statuses: asyncio.Queue[str] = asyncio.Queue()

        def status_callback(stage: str) -> None:
            loop.call_soon_threadsafe(statuses.put_nowait, stage)

        search_task = asyncio.create_task(run_in_threadpool(
            index.search,
            state["session_id"],
            state["user"],
            state["query"],
            k=state["top_k"],
            status_callback=status_callback,
        ))
        status_task = asyncio.create_task(statuses.get())
        while not search_task.done():
            done, _ = await asyncio.wait(
                (search_task, status_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if status_task in done:
                stage = status_task.result()
                text = {
                    "retrieving": "Retrieving relevant information...",
                    "reranking": "Reranking documents...",
                }.get(stage)
                if text:
                    writer({"type": "status", "stage": stage, "text": text})
                status_task = asyncio.create_task(statuses.get())
            if search_task in done:
                break
        if not status_task.done():
            status_task.cancel()
            try:
                await status_task
            except asyncio.CancelledError:
                pass
        hits = await search_task
        while not statuses.empty():
            stage = statuses.get_nowait()
            text = {
                "retrieving": "Retrieving relevant information...",
                "reranking": "Reranking documents...",
            }.get(stage)
            if text:
                writer({"type": "status", "stage": stage, "text": text})
        return {"hits": hits}

    async def retrieve_original(state: ChatState) -> dict:
        return await retrieve({**state, "query": state["question"]})

    async def answer(state: ChatState) -> dict:
        writer = get_stream_writer()
        writer({"type": "status", "stage": "generating", "text": "Generating response..."})
        complete = None
        async for event in chat.answer_astream(state["question"], state["hits"], state["history"]):
            writer(event)
            if event["type"] == "complete":
                complete = event
        if complete is None:
            raise RuntimeError("The streamed document answer did not complete.")
        return {"answer": complete["answer"], "cited_hits": complete["cited_hits"]}

    workflow = StateGraph(ChatState, input_schema=ChatInput)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("retrieve_original", retrieve_original)
    workflow.add_node("answer", answer)
    workflow.add_edge(START, "rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_conditional_edges("retrieve", next_step)
    workflow.add_edge("retrieve_original", "answer")
    workflow.add_edge("answer", END)
    return workflow.compile()
