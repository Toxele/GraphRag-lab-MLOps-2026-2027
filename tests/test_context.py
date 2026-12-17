from graphrag.domain import Hit
from graphrag.search.context import ContextBuilder


def test_context_budget_is_enforced_and_preserves_citations():
    builder = ContextBuilder()
    hits = [
        Hit(
            article_id=i,
            score=1,
            title=f"Article {i}",
            url="https://example.com",
            published_at="2023-01-01",
            evidence="word " * 500,
        )
        for i in range(5)
    ]
    value = builder.build("question", hits, 200)
    assert builder.count(value) <= 200
    assert "[0]" in value and "[4]" in value


def test_extractive_compression_keeps_relevant_sentence():
    builder = ContextBuilder()
    value = builder.excerpt(
        "Acme acquisition",
        "Weather is sunny. Acme announced an acquisition. Weather is sunny.",
        15,
        True,
    )
    assert "acquisition" in value
    assert value.count("Weather") <= 1


def test_source_names_do_not_displace_requested_financial_fact():
    text = (
        "DailyNews reported a new story. " * 10
        + "The business generates more revenue from payments. "
        + "Read more in DailyNews."
    )
    result = ContextBuilder.excerpt(
        "Does DailyNews report more revenue from payments?", text, 20, True, "DailyNews"
    )
    assert "revenue" in result


def test_negation_is_not_removed_from_deduplication_key():
    result = ContextBuilder.excerpt(
        "Acme profitable", "Acme is profitable. Acme is not profitable.", 100, True
    )
    assert "not profitable" in result and result.count("profitable") == 2


def test_list_headings_stay_attached_to_their_own_facts():
    body = (
        "Starz\n\nIs laying off more than 10% of its staff.\n\n"
        "Bandcamp\n\nEliminated 50% of its staff."
    )
    result = ContextBuilder.excerpt("Starz layoffs staff", body, 20, True)
    assert "Starz: Is laying off more than 10%" in result
    assert "Starz: Eliminated 50%" not in result
    fragments = [row[1] for row in ContextBuilder.sentences(body)]
    assert fragments == [
        "Starz: Is laying off more than 10% of its staff.",
        "Bandcamp: Eliminated 50% of its staff.",
    ]


def test_named_section_wins_over_unrelated_topical_list_items():
    body = (
        "Starz\n\nIs laying off more than 10% of its staff.\n\n"
        "Bandcamp\n\nThe video game industry layoffs eliminated 50% of its staff.\n\n"
        "Other Company\n\nThe entire video game industry faces layoffs and staff reductions."
    )
    result = ContextBuilder.excerpt(
        "Starz layoffs compared with the entire video game industry",
        body,
        40,
        True,
    )
    assert "Starz: Is laying off more than 10%" in result
    assert "50%" not in result


def test_source_heading_does_not_hide_requested_news_section():
    body = (
        "News\n\nDave Clark disputed reporting about Flexport.\n\n"
        "DailyNews+\n\nSubscribe to receive analysis and commentary about unrelated stories."
    )
    result = ContextBuilder.excerpt(
        "What did DailyNews report about Dave Clark and Flexport?", body, 25, True, "DailyNews"
    )
    assert "Dave Clark" in result and "Flexport" in result
