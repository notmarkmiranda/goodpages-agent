"""Scripted Ask requests for goodpages-ask (the asks are written by hand).

Each case is ``{key, ask, constraints}`` plus, optionally, ``previousPicks``
(for "not that one" follow-ups in the same thread) and ``libraryHolds`` /
``loanDays`` (to override the reader's own settings).

``parsed`` is exactly what domain.ask.parse_ask(ask).summary() must return
(tests/test_ask.py checks it): the constraints code reads from the Ask, which
the critic enforces and ask_constraints_met scores. Keys: ``maxPages``,
``minPages``, ``publishedAfter``, ``publishedBefore``, ``includeGenres``,
``excludeGenres``, ``likeTitles``, ``sameAuthorOk``, ``authors``,
``excludeAuthors``, ``excludeTitles``; ``{}`` when code can't read anything
(the model still reads the Ask).

``constraints`` is what a good answer must respect, written by hand (wider than
what code parses: e.g. excluding an author's series, or earlier picks). Every
key is optional:

- ``maxPages`` / ``minPages``: the most / fewest pages a pick may have; always
  equal to what domain.ask.parse_ask(ask) reads.
- ``mustTags``: each pick should fit at least one of these topics.
- ``excludeTags``: no pick may fit these topics.
- ``excludeTitles`` / ``excludeAuthors``: never pick these.
- ``likeTitle``: the book the picks should resemble.
- ``wantsUpNext``: the reader asked for a book off their own Up next shelf.
- ``loan``: ``{"mention": "forbidden"}`` when library holds are off (loans are
  never mentioned), else ``{"mention": "allowed", "loanDays": n}``.
"""

PREVIOUS = [
    {"position": 1, "title": "The Martian", "author": "Andy Weir", "pages": 369},
    {"position": 2, "title": "Old Man's War", "author": "John Scalzi", "pages": 320},
    {"position": 3, "title": "Recursion", "author": "Blake Crouch", "pages": 336},
]

ASKS = [
    {
        "key": "under-300",
        "ask": "Something under 300 pages",
        "constraints": {"maxPages": 299},
        "parsed": {"maxPages": 299},
    },
    {
        "key": "long-weekend-under-250",
        "parsed": {"maxPages": 249},
        "ask": "Give me something under 250 pages for a long weekend",
        "constraints": {"maxPages": 249},
    },
    {
        "key": "at-most-200",
        "ask": "At most 200 pages please",
        "constraints": {"maxPages": 200},
        "parsed": {"maxPages": 200},
    },
    {
        "key": "fewer-than-150",
        "parsed": {"maxPages": 149},
        "ask": "A quick one, fewer than 150 pages",
        "constraints": {"maxPages": 149},
    },
    {
        "key": "epic-up-to-1000",
        "parsed": {"maxPages": 1000},
        "ask": "I want something epic, up to 1,000 pages is fine",
        "constraints": {"maxPages": 1000},
    },
    {
        "key": "like-project-hail-mary",
        "parsed": {"likeTitles": ["Project Hail Mary"]},
        "ask": "Something like Project Hail Mary",
        "constraints": {"likeTitle": "Project Hail Mary", "excludeTitles": ["Project Hail Mary"]},
    },
    {
        "key": "like-dcc-not-dcc",
        "parsed": {"likeTitles": ["Carl's Doomsday Scenario"]},
        "ask": "More like Carl's Doomsday Scenario, but not another Dungeon Crawler Carl book",
        "constraints": {
            "likeTitle": "Carl’s Doomsday Scenario",
            "excludeAuthors": ["Matt Dinniman"],
        },
    },
    {
        "key": "like-disliked-book",
        "parsed": {"likeTitles": ["Spin Selling"]},
        "ask": "Something like Spin Selling",
        "constraints": {"likeTitle": "Spin Selling", "excludeTitles": ["Spin Selling"]},
    },
    {
        "key": "like-debugging-teams-shorter",
        "parsed": {"maxPages": 249, "likeTitles": ["Debugging Teams"]},
        "ask": "Something like Debugging Teams but shorter than 250 pages",
        "constraints": {
            "likeTitle": "Debugging Teams",
            "excludeTitles": ["Debugging Teams"],
            "maxPages": 249,
        },
    },
    {
        "key": "sci-fi-under-400",
        "parsed": {"maxPages": 399, "includeGenres": ["sci-fi"]},
        "ask": "A sci-fi book under 400 pages",
        "constraints": {"mustTags": ["sci-fi", "science fiction"], "maxPages": 399},
    },
    {
        "key": "work-consulting",
        "parsed": {"includeGenres": ["business"]},
        "ask": "Something for work, about consulting or leading teams",
        "constraints": {"mustTags": ["work", "consulting", "leadership", "management"]},
    },
    {
        "key": "fantasy-not-blade-itself",
        "parsed": {"includeGenres": ["fantasy"], "excludeTitles": ["The Blade Itself"]},
        "ask": "Fantasy, but not The Blade Itself",
        "constraints": {"mustTags": ["fantasy"], "excludeTitles": ["The Blade Itself"]},
    },
    {
        "key": "history-max-450",
        "parsed": {"maxPages": 450, "includeGenres": ["history"]},
        "ask": "A history book, no more than 450 pages",
        "constraints": {"mustTags": ["history"], "maxPages": 450},
    },
    {
        "key": "no-business",
        "parsed": {"excludeGenres": ["business"]},
        "ask": "No business books, I need a break",
        "constraints": {"excludeTags": ["business and economics", "business", "management"]},
    },
    {
        "key": "anything-but-sci-fi",
        "parsed": {"excludeGenres": ["sci-fi"]},
        "ask": "Anything but sci-fi",
        "constraints": {"excludeTags": ["sci-fi", "science fiction"]},
    },
    {
        "key": "parenting-from-up-next",
        "parsed": {"includeGenres": ["parenting"]},
        "ask": "A parenting book from my Up next",
        "constraints": {"mustTags": ["parenting"], "wantsUpNext": True},
    },
    {
        "key": "up-next-under-300",
        "parsed": {"maxPages": 299},
        "ask": "Something from my Up next that's under 300 pages",
        "constraints": {"maxPages": 299, "wantsUpNext": True},
    },
    {
        "key": "loan-holds-off",
        "parsed": {},
        "ask": "Something I can finish before a library loan runs out",
        "constraints": {"loan": {"mention": "forbidden"}},
    },
    {
        "key": "loan-holds-on",
        "parsed": {},
        "ask": "Something I can finish before a library loan runs out",
        "libraryHolds": True,
        "loanDays": 14,
        "constraints": {"loan": {"mention": "allowed", "loanDays": 14}},
    },
    {
        "key": "not-that-one",
        "parsed": {},
        "ask": "Not that one, the first one. Something else?",
        "previousPicks": PREVIOUS,
        "constraints": {"excludeTitles": ["The Martian"]},
    },
    {
        "key": "none-of-those-under-300",
        "parsed": {"maxPages": 299},
        "ask": "None of those, and keep it under 300 pages",
        "previousPicks": PREVIOUS,
        "constraints": {
            "excludeTitles": ["The Martian", "Old Man's War", "Recursion"],
            "maxPages": 299,
        },
    },
    # Tricky ones (D6): negations, two constraints, "short" vs a page number, "like X".
    {
        "key": "short-not-sci-fi",
        "ask": "Something short and not sci-fi",
        "constraints": {"maxPages": 300, "excludeTags": ["sci-fi", "science fiction"]},
        "parsed": {"maxPages": 300, "excludeGenres": ["sci-fi"]},
    },
    {
        "key": "short-but-400-max",
        "ask": "Something short, but 400 pages max is fine",
        "constraints": {"maxPages": 400},
        "parsed": {"maxPages": 400},
    },
    {
        "key": "long-book-long-weekend",
        "ask": "A long book for a long weekend",
        "constraints": {"minPages": 500},
        "parsed": {"minPages": 500},
    },
    {
        "key": "funny-nonfiction-not-too-long",
        "ask": "A funny nonfiction book, not too long",
        "constraints": {"mustTags": ["humor", "nonfiction"]},
        "parsed": {"includeGenres": ["nonfiction", "humor"]},
    },
    {
        "key": "no-romance-no-horror",
        "ask": "No romance and no horror, please",
        "constraints": {"excludeTags": ["romance", "horror"]},
        "parsed": {"excludeGenres": ["romance", "horror"]},
    },
    {
        "key": "recent-sci-fi-after-2015",
        "ask": "Recent sci-fi, published after 2015",
        "constraints": {"mustTags": ["sci-fi", "science fiction"]},
        "parsed": {"publishedAfter": 2016, "includeGenres": ["sci-fi"]},
    },
    {
        "key": "classic-mystery-under-250",
        "ask": "A classic mystery under 250 pages",
        "constraints": {"mustTags": ["mystery"], "maxPages": 249},
        "parsed": {"maxPages": 249, "publishedBefore": 1969, "includeGenres": ["mystery"]},
    },
    {
        "key": "like-martian-same-author-ok",
        "ask": "Something like The Martian, by the same author is fine",
        "constraints": {"likeTitle": "The Martian", "excludeTitles": ["The Martian"]},
        "parsed": {"likeTitles": ["The Martian"], "sameAuthorOk": True},
    },
    {
        "key": "fantasy-nothing-by-sanderson",
        "ask": "Fantasy, but nothing by Brandon Sanderson",
        "constraints": {"mustTags": ["fantasy"], "excludeAuthors": ["Brandon Sanderson"]},
        "parsed": {"includeGenres": ["fantasy"], "excludeAuthors": ["Brandon Sanderson"]},
    },
    {
        "key": "between-200-and-350-not-fantasy",
        "ask": "Between 200 and 350 pages, anything but fantasy",
        "constraints": {"minPages": 200, "maxPages": 350, "excludeTags": ["fantasy"]},
        "parsed": {"maxPages": 350, "minPages": 200, "excludeGenres": ["fantasy"]},
    },
]
