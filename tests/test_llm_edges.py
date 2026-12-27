"""The LLM methods read their settings and their neighbours as the guides describe.

Two cases that once failed without a useful message: the engine named as a keyword, and a query
that lost its best neighbour because both happened to carry the same automatic id.
"""

import pytest

import hmlc
from fakes import FakeEncoder, FakeLLM
from hmlc import LLMAgent, LLMRetrievalTraversal, LLMTraversal
from hmlc.errors import ConfigError


@pytest.mark.parametrize("cls", [LLMTraversal, LLMRetrievalTraversal, LLMAgent])
def test_the_engine_can_be_named_as_a_keyword(taxonomy, cls):
    model = cls(taxonomy, backend="transformers")
    assert model.config.backend == "transformers" and model._backend is None
    with pytest.raises(ConfigError, match="backend must be auto, vllm or transformers"):
        cls(taxonomy, backend="openai")


def test_an_engine_object_is_still_used_as_it_is(taxonomy):
    engine = FakeLLM()
    model = hmlc.create("llm-traversal", taxonomy, backend=engine)
    assert model.backend is engine and model.config.backend == "auto"


def test_a_query_keeps_a_neighbour_that_only_shares_its_automatic_id(data):
    # Training records without ids are numbered "1", "2", ...; so are plain texts passed to
    # predict. The best neighbour of a text may therefore carry the same id.
    train = hmlc.Corpus.from_records(
        [{"text": d.text, "labels": sorted(d.labels)} for d in data.train], taxonomy=data.taxonomy
    )
    model = LLMRetrievalTraversal(
        data.taxonomy, backend=FakeLLM(), encoder=FakeEncoder(), progress=False, descriptions=False
    )
    model._index(train)
    near_copy = data.train[0].text + " Indeed."
    by_position = model._neighbours(["1"], [near_copy])["1"]
    by_own_id = model._neighbours(["q"], [near_copy])["q"]
    assert by_position[0][0] == by_own_id[0][0] == 0


def test_a_training_document_is_still_left_out_of_its_own_neighbours(data):
    model = LLMRetrievalTraversal(
        data.taxonomy, backend=FakeLLM(), encoder=FakeEncoder(), progress=False, descriptions=False
    )
    model._index(data.train)
    first = data.train[0]
    assert 0 not in [row for row, _ in model._neighbours([first.id], [first.text])[first.id]]
