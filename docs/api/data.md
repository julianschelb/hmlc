# Taxonomy and data

A taxonomy is a tree of named nodes, and a corpus is an ordered collection of documents checked
against it. [Use your own data](../data-format.md) shows the files they are read from.

## Taxonomy

`ROOT` (the string `"ROOT"`) is the reserved id of the implicit root: the parent of every node
of level 1.

::: hmlc.taxonomy.Taxonomy

::: hmlc.taxonomy.load_taxonomy

::: hmlc.taxonomy.Node

## Documents and corpora

::: hmlc.documents.Document

::: hmlc.documents.LabelledDocument

::: hmlc.corpus.Corpus

## Datasets

::: hmlc.datasets.Dataset

::: hmlc.datasets.load_dataset

::: hmlc.datasets.load_example

## Input conversion

Every method accepts texts, records, DataFrames, file paths, documents and corpora.
`hmlc.inputs.as_corpus` is the one function that converts them. It is not exported from `hmlc`
itself; import it from `hmlc.inputs` or `hmlc.preprocessing`.

::: hmlc.inputs.as_corpus
