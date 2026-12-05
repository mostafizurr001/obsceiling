"""Loaders that turn public datasets into `AnnotatedTrajectory` records.

An adapter must only assert what the source dataset actually annotates. Anything
it does not annotate stays `unknown`; it is never defaulted.
"""
