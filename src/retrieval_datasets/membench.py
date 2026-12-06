"""Prepare conversation turns and relevance labels for MemBench."""
import json
from typing import Any

from .contracts import Document, Query, RetrievalDataset


def _doc_text(message: dict[str, Any]) -> str:
    user_text = message.get("user_message", message.get("user", ""))
    assistant_text = message.get("assistant_message", message.get("assistant", ""))
    parts = [
        f"User: {user_text}" if user_text else "",
        f"Assistant: {assistant_text}" if assistant_text else "",
        f"Place: {message['place']}" if message.get("place") else "",
        f"Time: {message['time']}" if message.get("time") else "",
    ]
    text = " ".join(part for part in parts if part).strip()
    if not text:
        raise ValueError(f"MemBench message contains no searchable text: {message}")
    return text


def prepare_data(dataset: dict[str, Any]) -> RetrievalDataset:
    documents: list[Document] = []
    queries: list[Query] = []
    relevance: dict[str, tuple[str, ...]] = {}

    for group in ("roles", "events"):
        trajectories = dataset.get(group)
        if not isinstance(trajectories, list):
            raise ValueError(f"MemBench dataset must contain a '{group}' list.")

        for trajectory in trajectories:
            trajectory_id = str(trajectory.get("tid"))
            scope_id = f"{group}:{trajectory_id}"
            message_list = trajectory.get("message_list")
            if not isinstance(message_list, list):
                raise ValueError(
                    f"Trajectory {scope_id} has no valid message_list."
                )

            doc_ids_by_coordinate: dict[tuple[int, int], str] = {}
            for session_index, session in enumerate(message_list):
                if not isinstance(session, list):
                    raise ValueError(
                        f"Session {session_index} in {scope_id} must be a list."
                    )
                for message in session:
                    if not isinstance(message, dict):
                        raise ValueError(
                            f"Messages in {scope_id} must be JSON objects."
                        )
                    raw_sid = message.get("sid", message.get("mid"))
                    if raw_sid is None:
                        raise ValueError(
                            f"Message in {scope_id} has no sid/mid identifier."
                        )
                    sid = int(raw_sid)
                    coordinate = (session_index, sid)
                    if coordinate in doc_ids_by_coordinate:
                        raise ValueError(
                            f"Duplicate message coordinate {coordinate} in {scope_id}."
                        )

                    doc_id = f"{group}:{trajectory_id}:{sid}:{session_index}"
                    doc_ids_by_coordinate[coordinate] = doc_id
                    documents.append(
                        Document(
                            id=doc_id,
                            scope_id=scope_id,
                            text=_doc_text(message),
                        )
                    )

            qa = trajectory.get("QA")
            if not isinstance(qa, dict):
                raise ValueError(f"Trajectory {scope_id} has no QA object.")
            question = qa.get("question")
            target_step_ids = qa.get("target_step_id")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Trajectory {scope_id} has no valid QA question.")
            if not isinstance(target_step_ids, list) or not target_step_ids:
                raise ValueError(
                    f"QA in {scope_id} has no target_step_id relevance labels."
                )

            expected_doc_ids = []
            for target in target_step_ids:
                if not isinstance(target, list) or len(target) != 2:
                    raise ValueError(
                        f"Invalid target_step_id {target!r} in {scope_id}."
                    )
                sid, session_index = int(target[0]), int(target[1])
                try:
                    expected_doc_ids.append(
                        doc_ids_by_coordinate[(session_index, sid)]
                    )
                except KeyError as error:
                    raise ValueError(
                        f"Target {target!r} in {scope_id} does not match a message."
                    ) from error

            query_text = question.strip()
            if qa.get("time"):
                query_text += f" ({qa['time']})"
            query_id = f"{group}:{trajectory_id}:{qa.get('qid', 0)}"
            queries.append(Query(
                id=query_id,
                text=query_text,
                group=group,
                scope_id=scope_id,
                report_fields={"trajectory_id": trajectory_id},
            ))
            relevance[query_id] = tuple(dict.fromkeys(expected_doc_ids))

    if not documents or not queries:
        raise ValueError("The selected MemBench scenario contains no data.")
    return RetrievalDataset(documents, queries, relevance)


def load(config: dict[str, Any]) -> RetrievalDataset:
    dataset_path = config["dataset_path"]
    if not dataset_path.is_file():
        raise FileNotFoundError(f"MemBench dataset file does not exist: {dataset_path}")

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, dict):
        raise ValueError("The selected MemBench JSON must contain an object.")
    return prepare_data(dataset)
