"""Step 2 of SAEarth: interpret each sparse dimension in natural language.

An image-only language-model agent explores satellite images of the locations where a
dimension is active or inactive, writes a description, and refines it against a
validation fidelity score; the final description is scored once on held-out locations
and given a short label.
"""

from .interpret import interpret_dimensions
