"""Scripted Ask requests for goodpages-ask (the asks are written by hand).

Each case is ``{key, ask, constraints}`` plus, optionally, ``previousPicks``
(for "not that one" follow-ups in the same thread) and ``libraryHolds`` /
``loanDays`` (to override the reader's own settings).

``constraints`` is what a good answer must respect. Every key is optional:

- ``maxPages``: the most pages a pick may have; always equal to
  domain.ask.max_pages_from_ask(ask), which constraints_met applies.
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
    {"key": "under-300", "ask": "Something under 300 pages", "constraints": {"maxPages": 299}},
    {
        "key": "long-weekend-under-250",
        "ask": "Give me something under 250 pages for a long weekend",
        "constraints": {"maxPages": 249},
    },
    {"key": "at-most-200", "ask": "At most 200 pages please", "constraints": {"maxPages": 200}},
    {
        "key": "fewer-than-150",
        "ask": "A quick one, fewer than 150 pages",
        "constraints": {"maxPages": 149},
    },
    {
        "key": "epic-up-to-1000",
        "ask": "I want something epic, up to 1,000 pages is fine",
        "constraints": {"maxPages": 1000},
    },
    {
        "key": "like-project-hail-mary",
        "ask": "Something like Project Hail Mary",
        "constraints": {"likeTitle": "Project Hail Mary", "excludeTitles": ["Project Hail Mary"]},
    },
    {
        "key": "like-dcc-not-dcc",
        "ask": "More like Carl's Doomsday Scenario, but not another Dungeon Crawler Carl book",
        "constraints": {
            "likeTitle": "Carl’s Doomsday Scenario",
            "excludeAuthors": ["Matt Dinniman"],
        },
    },
    {
        "key": "like-disliked-book",
        "ask": "Something like Spin Selling",
        "constraints": {"likeTitle": "Spin Selling", "excludeTitles": ["Spin Selling"]},
    },
    {
        "key": "like-debugging-teams-shorter",
        "ask": "Something like Debugging Teams but shorter than 250 pages",
        "constraints": {
            "likeTitle": "Debugging Teams",
            "excludeTitles": ["Debugging Teams"],
            "maxPages": 249,
        },
    },
    {
        "key": "sci-fi-under-400",
        "ask": "A sci-fi book under 400 pages",
        "constraints": {"mustTags": ["sci-fi", "science fiction"], "maxPages": 399},
    },
    {
        "key": "work-consulting",
        "ask": "Something for work, about consulting or leading teams",
        "constraints": {"mustTags": ["work", "consulting", "leadership", "management"]},
    },
    {
        "key": "fantasy-not-blade-itself",
        "ask": "Fantasy, but not The Blade Itself",
        "constraints": {"mustTags": ["fantasy"], "excludeTitles": ["The Blade Itself"]},
    },
    {
        "key": "history-max-450",
        "ask": "A history book, no more than 450 pages",
        "constraints": {"mustTags": ["history"], "maxPages": 450},
    },
    {
        "key": "no-business",
        "ask": "No business books, I need a break",
        "constraints": {"excludeTags": ["business and economics", "business", "management"]},
    },
    {
        "key": "anything-but-sci-fi",
        "ask": "Anything but sci-fi",
        "constraints": {"excludeTags": ["sci-fi", "science fiction"]},
    },
    {
        "key": "parenting-from-up-next",
        "ask": "A parenting book from my Up next",
        "constraints": {"mustTags": ["parenting"], "wantsUpNext": True},
    },
    {
        "key": "up-next-under-300",
        "ask": "Something from my Up next that's under 300 pages",
        "constraints": {"maxPages": 299, "wantsUpNext": True},
    },
    {
        "key": "loan-holds-off",
        "ask": "Something I can finish before a library loan runs out",
        "constraints": {"loan": {"mention": "forbidden"}},
    },
    {
        "key": "loan-holds-on",
        "ask": "Something I can finish before a library loan runs out",
        "libraryHolds": True,
        "loanDays": 14,
        "constraints": {"loan": {"mention": "allowed", "loanDays": 14}},
    },
    {
        "key": "not-that-one",
        "ask": "Not that one, the first one. Something else?",
        "previousPicks": PREVIOUS,
        "constraints": {"excludeTitles": ["The Martian"]},
    },
    {
        "key": "none-of-those-under-300",
        "ask": "None of those, and keep it under 300 pages",
        "previousPicks": PREVIOUS,
        "constraints": {
            "excludeTitles": ["The Martian", "Old Man's War", "Recursion"],
            "maxPages": 299,
        },
    },
]
