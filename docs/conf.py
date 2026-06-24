# Sphinx configuration for legged_estimation documentation.
# Uses the sphinx-book-theme + Indigo/Teal PyData palette + MyST Markdown stack (matching MBFPO / mjlab).

from __future__ import annotations

from pathlib import Path

import sphinx_book_theme

project = "legged_estimation"
copyright = "2026, Denglin Cheng and Contributors"
author = "Denglin Cheng"
version = "0.1.0"
release = "0.1.0"

extensions = [
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.extlinks",
    "sphinxcontrib.bibtex",
    "sphinx_copybutton",
    "sphinx_design",
]

# MyST Markdown configuration: supports $...$, $$...$$, amsmath environments, and ::: fenced directives.
myst_enable_extensions = [
    "amsmath",
    "attrs_block",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "substitution",
]
myst_heading_anchors = 3
myst_dmath_allow_labels = True
myst_dmath_allow_space = True
myst_dmath_allow_digits = True

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

master_doc = "index"

mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"
mathjax3_config = {
    "tex": {
        "inlineMath": [["\\(", "\\)"]],
        "displayMath": [["\\[", "\\]"]],
        "processEscapes": True,
    },
}

bibtex_bibfiles = ["source/_static/refs.bib"]
bibtex_default_style = "unsrt"

extlinks = {
    "issue": ("https://github.com/denglinc/legged_estimation/issues/%s", "#%s"),
    "repo": ("https://github.com/denglinc/legged_estimation/blob/main/%s", "%s"),
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

exclude_patterns = [
    "_build",
    "archive",
    "dev",
    "Thumbs.db",
    ".DS_Store",
    "README.md",
]

suppress_warnings = [
    "myst.header",
]

language = "en"

# Theme configuration (matching MBFPO & mjlab's sphinx-book-theme setup)
html_title = "legged_estimation Documentation"
html_baseurl = "https://denglinc.github.io/legged_estimation/"
html_theme_path = [sphinx_book_theme.get_html_theme_path()]
html_theme = "sphinx_book_theme"
html_show_copyright = True
html_show_sphinx = False
html_last_updated_fmt = ""

html_static_path = ["source/_static"]
html_css_files = ["css/custom.css"]

html_theme_options = {
    "path_to_docs": "docs/",
    "collapse_navigation": True,
    # Prevent pydata-sphinx-theme >= 0.16/0.20 from injecting a default
    # navbar_persistent search button into #pst-header, which renders a hidden
    # duplicate .primary-toggle first in the DOM and intercepts querySelector().
    "navbar_start": [],
    "navbar_center": [],
    "navbar_end": [],
    "navbar_persistent": [],
    "repository_url": "https://github.com/denglinc/legged_estimation",
    "repository_branch": "main",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "use_sidenotes": True,
    "logo": {
        "text": "legged_estimation",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/denglinc/legged_estimation",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
        {
            "name": "Issues & Discussions",
            "url": "https://github.com/denglinc/legged_estimation/issues",
            "icon": "fa-solid fa-comments",
            "type": "fontawesome",
        },
        {
            "name": "Source Code",
            "url": "https://github.com/denglinc/legged_estimation/tree/main/src/legged_estimation",
            "icon": "fa-solid fa-code",
            "type": "fontawesome",
        },
    ],
    "icon_links_label": "Quick Links",
}

html_sidebars = {
    "**": [
        "navbar-logo.html",
        "icon-links.html",
        "search-field.html",
        "sbt-sidebar-nav.html",
    ]
}

# Copybutton settings: strip shell prompts when copying bash snippets.
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

LEGACY_REDIRECTS = {
    "contact_aided_ekf.html": "source/ekf/index.html",
    "contact_aided_mhe.html": "source/mhe/index.html",
    "contact.html": "source/foundations/contact_gmo.html",
    "solvers.html": "source/mhe/solvers.html",
    "calibration.html": "source/calibration/index.html",
    "results_b1.html": "source/results/b1.html",
    "results_g1.html": "source/results/g1.html",
    "results_calibration.html": "source/results/calibration.html",
}


def _customize_sidebar_toctree(app, pagename, templatename, context, doctree):
    """Promote 'Overview' to a bold peer caption and link all section captions to their first page."""
    orig_generate = context.get("generate_toctree_html")
    if orig_generate is None:
        return

    def generate_toctree_html(*args, **kwargs):
        out = orig_generate(*args, **kwargs)
        kind = kwargs.get("kind") if "kind" in kwargs else (args[0] if args else None)
        if kind != "sidebar" or not out:
            return out

        from bs4 import BeautifulSoup

        soup = out if isinstance(out, BeautifulSoup) else BeautifulSoup(str(out), "html.parser")

        for p in soup.find_all("p", class_="caption"):
            next_ul = p.find_next_sibling("ul")
            first_a = next_ul.find("a", href=True) if next_ul else None
            if first_a is not None and p.find("a") is None:
                link = soup.new_tag(
                    "a",
                    href=first_a["href"],
                    attrs={"class": ["reference", "internal", "caption-link"]},
                )
                for child in list(p.contents):
                    link.append(child.extract())
                p.append(link)

        first_el = next((el for el in soup.contents if getattr(el, "name", None)), None)
        if first_el is not None and first_el.name == "ul":
            items = first_el.find_all("li", recursive=False)
            if len(items) == 1:
                a = items[0].find("a", href=True)
                if a is not None:
                    is_current = "current" in (items[0].get("class") or [])
                    p_classes = ["caption"] + (["caption-active"] if is_current else [])
                    p = soup.new_tag(
                        "p",
                        attrs={"aria-level": "2", "class": p_classes, "role": "heading"},
                    )
                    link_classes = ["reference", "internal", "caption-link"] + (
                        ["active"] if is_current else []
                    )
                    link = soup.new_tag("a", href=a["href"], attrs={"class": link_classes})
                    span = soup.new_tag("span", attrs={"class": ["caption-text"]})
                    span.string = a.get_text()
                    link.append(span)
                    p.append(link)
                    first_el.replace_with(p)

        return soup if isinstance(out, BeautifulSoup) else str(soup)

    context["generate_toctree_html"] = generate_toctree_html


def _write_legacy_redirects(app, exception) -> None:
    """Write HTML meta-refresh redirects for pre-Sphinx flat URLs."""
    if exception is not None or app.builder.format != "html":
        return
    outdir = Path(app.outdir)
    for old_name, target in LEGACY_REDIRECTS.items():
        html = (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8">\n'
            f'  <meta http-equiv="refresh" content="0; url={target}">\n'
            f'  <link rel="canonical" href="{target}">\n'
            f"  <title>Redirecting to {target}</title>\n"
            "</head>\n"
            "<body>\n"
            f'  <p>This page has moved to <a href="{target}">{target}</a>.</p>\n'
            "</body>\n"
            "</html>\n"
        )
        (outdir / old_name).write_text(html, encoding="utf-8")


def setup(app) -> None:
    app.connect("html-page-context", _customize_sidebar_toctree, priority=900)
    app.connect("build-finished", _write_legacy_redirects)
