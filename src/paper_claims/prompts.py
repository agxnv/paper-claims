"""Preguntas para Tev1. El texto del paper va siempre en `state`, separado de las instrucciones."""

RELEVANCE_QUESTION = {
    "type": "noul",
    "instructions": "Is this sentence from a scientific paper relevant to the research project described in the state?",
    "criteria": {
        "true": "the sentence gives information, a claim or a result that is useful for this project",
        "false": "the sentence is about something else or too generic to be useful for this project",
    },
}

RELATION_QUESTION = {
    "type": "choice",
    "instructions": "Two sentences from different scientific papers. What is the relation between what they claim?",
    "criteria": {
        "coincide": "they state the same or compatible claims or findings about the same thing",
        "contradice": "they state incompatible claims or findings about the same thing",
        "no_relacionadas": "they are about different things, so they neither agree nor disagree",
    },
}

RELATION_CHECK_QUESTION = {
    "type": "choice",
    "instructions": "Sentence A comes from one paper; sentence B and the extra passages come from another paper. "
                    "Taking into account everything the second paper says, what is the relation between the claims?",
    "criteria": RELATION_QUESTION["criteria"],
}
