"""
Operators module
"""

import re


class Operators:
    """
    Parses query operators.

      - A query that starts with "-" runs a dissimilar dense vector search
      - A word that starts with "-" excludes keyword matches with that term
      - A backslash escapes a leading "-" (i.e. "\\-1 degrees")
    """

    # Leading hyphen at the start of a word, with any escape characters
    HYPHEN = re.compile(r"(^|\s)(\\*-)")

    # Escaped leading hyphen at the start of a word
    ESCAPED = re.compile(r"(^|\s)\\(\\*-)")

    @staticmethod
    def negate(query):
        """
        Parses a leading "-" from a query.

        Args:
            query: input query

        Returns:
            (query, True) if query starts with "-", (query, False) otherwise
        """

        if isinstance(query, str) and "-" in query:
            # Leading "-" must be followed by text
            negate = len(query) > 1 and query[0] == "-" and not query[1].isspace()
            query = query[1:] if negate else query

            # Remove escape characters
            return Operators.ESCAPED.sub(r"\1\2", query) if "\\" in query else query, negate

        return query, False

    @staticmethod
    def exclude(query):
        """
        Splits a query into terms and excluded terms. Excluded terms start with "-".

        Args:
            query: input query

        Returns:
            (terms, excluded terms)
        """

        # No operators
        if "-" not in query:
            return query, ""

        terms, excludes = [], []
        for word in query.split():
            if len(word) > 1 and word[0] == "-":
                excludes.append(word[1:])
            else:
                terms.append(Operators.ESCAPED.sub(r"\1\2", word))

        return " ".join(terms), " ".join(excludes)

    @staticmethod
    def escape(query):
        """
        Escapes operators in a query, so the query is searched as-is.

        Args:
            query: input query

        Returns:
            escaped query
        """

        return Operators.HYPHEN.sub(r"\1\\\2", query) if isinstance(query, str) else query
