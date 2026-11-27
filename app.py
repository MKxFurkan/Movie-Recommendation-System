"""Movie Explorer: Streamlit UI for a content-based movie recommender."""

from html import escape
from pathlib import Path

import joblib
import numpy as np
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
TMDB_MOVIE_URL = "https://api.themoviedb.org/3/movie/{movie_id}"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500/"
TOP_N = 5
CAROUSEL_HEIGHT = 630

FONTS_URL = (
    "https://fonts.googleapis.com/css2?family=Anton"
    "&family=Inter:wght@400;500;600&display=swap"
)

PAGE_CSS = f"""
<style>
@import url('{FONTS_URL}');

.stApp {{
    background: radial-gradient(ellipse 80% 45% at 50% 0%, #221a30 0%, #0d0c10 70%) #0d0c10;
}}
.stApp, .stApp p, .stApp input, .stApp button {{ font-family: 'Inter', sans-serif; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1120px; padding-top: 3.5rem; padding-bottom: 2rem; }}

.hero {{ text-align: center; padding: 1rem 0 2rem; }}
.hero h1 {{
    font-family: 'Anton', 'Oswald', Impact, sans-serif; font-weight: 400;
    font-size: clamp(3rem, 9vw, 6.4rem); line-height: .98; letter-spacing: .01em;
    text-transform: uppercase; color: #f4f0e8; margin: 0; padding: 0;
}}
.hero h1 span {{ display: block; }}
.hero h1 .outline {{ color: #b9aec9; }}
@supports (-webkit-text-stroke: 1px black) {{
    .hero h1 .outline {{ color: transparent; -webkit-text-stroke: 1.5px #b9aec9; }}
}}
.divider {{ display: flex; align-items: center; gap: 1rem; margin: 1.4rem auto; max-width: 560px; }}
.divider::before, .divider::after {{ content: ""; flex: 1; height: 1px; background: #d1ad63; opacity: .45; }}
.divider small {{ color: #d1ad63; letter-spacing: .3em; font-size: .68rem; text-transform: uppercase; }}
.hero p {{ color: #a9a3b3; max-width: 520px; margin: 0 auto; line-height: 1.7; }}

.section-title {{
    font-family: 'Anton', 'Oswald', Impact, sans-serif; text-transform: uppercase;
    font-size: clamp(1.5rem, 4vw, 2.1rem); letter-spacing: .03em; color: #f4f0e8;
    border-left: 3px solid #d1ad63; padding-left: .8rem; margin: 2.4rem 0 .3rem; line-height: 1.2;
}}
.section-note {{ color: #a9a3b3; font-size: .9rem; margin: 0 0 .5rem 1rem; }}

[data-testid="stSelectbox"] label p {{
    color: #a9a3b3; text-transform: uppercase; letter-spacing: .18em; font-size: .72rem;
}}
[data-testid="stSelectbox"] .react-aria-ComboBox > div {{
    height: 3.6rem; min-height: 3.6rem; border-radius: 8px;
}}
[data-testid="stSelectbox"] input {{ font-size: 1.1rem; padding-left: .5rem; }}
.stButton button {{
    background: #d1ad63; color: #16121c; border: 1px solid #d1ad63; border-radius: 6px;
    min-height: 3.6rem; transition: background .2s, transform .2s;
}}
.stButton button p {{ font-weight: 600; letter-spacing: .12em; text-transform: uppercase; font-size: .9rem; }}
.stButton button:hover {{ background: #e2c27e; border-color: #e2c27e; color: #16121c; transform: translateY(-1px); }}
.stButton button:disabled {{ background: #2a2533; border-color: #2a2533; color: #6f697a; transform: none; }}

.attribution {{
    border-top: 1px solid #2a2533; margin-top: 3.5rem; padding-top: 1.2rem;
    text-align: center; color: #7d7789; font-size: .76rem;
}}
</style>
"""

CAROUSEL_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="__FONTS_URL__">
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: transparent; overflow: hidden; font-family: 'Inter', sans-serif; }
:root { --card: 290px; }
.track {
    display: flex; align-items: center; gap: 0; height: 550px;
    overflow-x: auto; scroll-snap-type: x mandatory; scrollbar-width: none;
    padding: 0 calc(50% - var(--card) / 2); outline: none;
    -webkit-mask-image: linear-gradient(90deg, transparent, #000 9%, #000 91%, transparent);
    mask-image: linear-gradient(90deg, transparent, #000 9%, #000 91%, transparent);
}
.track::-webkit-scrollbar { display: none; }
.slot { flex: 0 0 var(--card); scroll-snap-align: center; scroll-snap-stop: always; }
.card {
    background: #17141d; border: 1px solid #2c2737; border-radius: 14px; padding: 10px;
    cursor: pointer; transform: scale(var(--scale, .86)); opacity: var(--fade, .5);
    transition: border-color .3s, box-shadow .3s, background .3s;
    will-change: transform, opacity;
}
.slot.active .card {
    background: #1f1929; border-color: #d1ad63;
    box-shadow: 0 10px 22px rgba(0,0,0,.55), 0 0 20px rgba(209,173,99,.16);
}
.poster {
    position: relative; aspect-ratio: 2 / 3; border-radius: 8px; overflow: hidden;
    background: linear-gradient(160deg, #332743, #141118);
}
.poster img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
.fallback {
    position: absolute; inset: 0; display: flex; flex-direction: column; gap: 8px;
    align-items: center; justify-content: center; text-align: center; padding: 16px;
    color: #8d849c; font-size: 11px; letter-spacing: .2em; text-transform: uppercase;
}
.fallback b { font: 400 54px 'Anton', Impact, sans-serif; color: #d1ad63; opacity: .75; }
.rank {
    position: absolute; top: 8px; left: 8px; z-index: 1; background: rgba(13,12,16,.82);
    color: #d1ad63; border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 600;
}
.title {
    font: 400 22px/1.2 'Anton', 'Oswald', Impact, sans-serif; text-transform: uppercase;
    letter-spacing: .03em; color: #f4f0e8; text-align: center; margin-top: 10px; height: 54px;
    display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; overflow: hidden;
}
.controls { display: flex; justify-content: center; align-items: center; gap: 18px; height: 70px; }
.arrow {
    width: 42px; height: 42px; border-radius: 50%; border: 1px solid #3a3347;
    background: #17141d; color: #d1ad63; font-size: 18px; cursor: pointer;
}
.arrow:hover:not(:disabled), .arrow:focus-visible { border-color: #d1ad63; }
.arrow:disabled { opacity: .3; cursor: default; }
.count { color: #a9a3b3; font-size: 12px; letter-spacing: .2em; min-width: 56px; text-align: center; }
@media (max-width: 600px) { :root { --card: 250px; } }
@media (prefers-reduced-motion: reduce) { .card { transition: none; } }
</style>
</head>
<body>
<div class="track" tabindex="0" role="region" aria-label="Recommended movies">__CARDS__</div>
<div class="controls">
    <button class="arrow" id="prev" aria-label="Previous movie">&#8592;</button>
    <span class="count" id="count" aria-live="polite"></span>
    <button class="arrow" id="next" aria-label="Next movie">&#8594;</button>
</div>
<script>
const track = document.querySelector('.track');
const slots = [...document.querySelectorAll('.slot')];
const prev = document.getElementById('prev');
const next = document.getElementById('next');
const count = document.getElementById('count');
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let active = 0, queued = false;

const centreOf = el => { const r = el.getBoundingClientRect(); return r.left + r.width / 2; };

// Size every card by its distance from the centre, so scaling follows the scroll.
function paint() {
    queued = false;
    const mid = centreOf(track);
    let best = Infinity;
    slots.forEach((slot, i) => {
        const distance = Math.abs(centreOf(slot) - mid);
        const closeness = Math.max(0, 1 - distance / slot.offsetWidth);
        slot.style.setProperty('--scale', (0.86 + 0.14 * closeness).toFixed(3));
        slot.style.setProperty('--fade', (0.5 + 0.5 * closeness).toFixed(3));
        if (distance < best) { best = distance; active = i; }
    });
    slots.forEach((slot, i) => slot.classList.toggle('active', i === active));
    prev.disabled = active === 0;
    next.disabled = active === slots.length - 1;
    count.textContent = (active + 1) + ' / ' + slots.length;
}
function schedule() { if (!queued) { queued = true; requestAnimationFrame(paint); } }
function goTo(i) {
    const slot = slots[Math.max(0, Math.min(slots.length - 1, i))];
    track.scrollBy({ left: centreOf(slot) - centreOf(track), behavior: calm ? 'auto' : 'smooth' });
}
track.addEventListener('scroll', schedule, { passive: true });
window.addEventListener('resize', () => { goTo(active); schedule(); });
prev.addEventListener('click', () => goTo(active - 1));
next.addEventListener('click', () => goTo(active + 1));
slots.forEach((slot, i) => slot.addEventListener('click', () => goTo(i)));
track.addEventListener('keydown', e => {
    if (e.key === 'ArrowLeft') { e.preventDefault(); goTo(active - 1); }
    if (e.key === 'ArrowRight') { e.preventDefault(); goTo(active + 1); }
});
document.querySelectorAll('.poster img').forEach(img =>
    img.addEventListener('error', () => img.remove()));
paint();
</script>
</body>
</html>
"""


# ---------- Data and recommendations ----------

@st.cache_resource(show_spinner="Loading the movie library...")
def load_artifacts():
    """Load the precomputed artifacts once. Nothing is recalculated here."""
    movies = joblib.load(ARTIFACTS_DIR / "movies.pkl")
    similarity = joblib.load(ARTIFACTS_DIR / "similarity.pkl")
    return movies, similarity


@st.cache_data
def movie_labels(_movies):
    """Dropdown labels. Repeated titles get their TMDB ID so they can be told apart."""
    repeated = _movies["title"].duplicated(keep=False)
    return [
        f"{title}  (ID {movie_id})" if is_repeated else str(title)
        for title, movie_id, is_repeated in zip(_movies["title"], _movies["movie_id"], repeated)
    ]


def recommend(position, movies, similarity, top_n=TOP_N):
    """Same ranking as the notebook's recommend(), returning rows instead of printing.

    `position` is the row number (as used by iloc), which is what the similarity
    matrix is ordered by. DataFrame index labels have gaps after dropna().
    """
    distances = sorted(
        enumerate(similarity[position]), reverse=True, key=lambda x: x[1]
    )
    picks = [i for i, _ in distances[1 : top_n + 1]]
    return movies.iloc[picks]


# ---------- TMDB ----------

def get_token():
    try:
        return str(st.secrets["TMDB_API_READ_ACCESS_TOKEN"]).strip() or None
    except Exception:  # missing file, missing key, or invalid TOML
        return None


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def fetch_poster_url(movie_id, _token):
    """Return a poster URL, or None if TMDB has none.

    Request failures raise, so they are never cached and can be retried.
    The leading underscore keeps the token out of the cache key.
    """
    response = requests.get(
        TMDB_MOVIE_URL.format(movie_id=movie_id),
        headers={"Authorization": f"Bearer {_token}", "accept": "application/json"},
        timeout=8,
    )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    data = response.json()
    path = data.get("poster_path") if isinstance(data, dict) else None
    if not isinstance(path, str) or not path.strip("/"):
        return None
    return TMDB_IMAGE_BASE + path.lstrip("/")


def fetch_posters(movie_ids):
    """Return (poster URLs, warning message or None). Never raises for API problems."""
    posters = [None] * len(movie_ids)
    token = get_token()
    if token is None:
        return posters, (
            "Posters are off: add TMDB_API_READ_ACCESS_TOKEN to "
            ".streamlit/secrets.toml, then restart the app."
        )

    warning = None
    for i, movie_id in enumerate(movie_ids):
        try:
            posters[i] = fetch_poster_url(int(movie_id), token)
        except requests.HTTPError as error:
            status = error.response.status_code
            if status in (401, 403):
                return posters, "TMDB rejected the access token. Check that it is the Read Access Token."
            warning = f"TMDB returned an error (HTTP {status}) for some posters. Try again shortly."
        except (requests.ConnectionError, requests.Timeout):
            # Stop here rather than waiting for a timeout on every remaining movie.
            return posters, "Couldn't reach TMDB. Check your connection and try again."
        except (requests.RequestException, ValueError, UnicodeError):
            warning = "Some posters couldn't be loaded because of an invalid request or response."
    return posters, warning


# ---------- UI ----------

def render_hero():
    st.html(
        """
        <div class="hero">
            <h1><span class="outline">Movie</span><span>Explorer</span></h1>
            <div class="divider"><small>Find your next film</small></div>
            <p>Pick a movie you love and discover five others with a similar story,
            genre, cast and director.</p>
        </div>
        """
    )


def build_card(rank, title, poster_url):
    safe_title = escape(str(title))
    image = (
        f'<img src="{escape(poster_url)}" alt="Poster of {safe_title}">'
        if poster_url else ""
    )
    return f"""
    <div class="slot">
        <article class="card">
            <div class="poster">
                <span class="rank">#{rank}</span>
                <div class="fallback"><b>{escape(str(title)[:1])}</b>No poster</div>
                {image}
            </div>
            <h3 class="title" title="{safe_title}">{safe_title}</h3>
        </article>
    </div>
    """


def render_carousel(titles, posters):
    cards = "".join(
        build_card(rank, title, poster)
        for rank, (title, poster) in enumerate(zip(titles, posters), start=1)
    )
    page = CAROUSEL_TEMPLATE.replace("__FONTS_URL__", FONTS_URL).replace("__CARDS__", cards)
    st.iframe(page, height=CAROUSEL_HEIGHT)


def main():
    st.set_page_config(page_title="Movie Explorer", page_icon="🎬", layout="wide")
    st.html(PAGE_CSS)
    render_hero()

    try:
        movies, similarity = load_artifacts()
    except FileNotFoundError:
        st.error("Artifacts not found. Place movies.pkl and similarity.pkl in the artifacts/ folder.")
        st.stop()
    except Exception as error:
        st.error(
            "The artifacts couldn't be loaded. Run the app in the same environment "
            f"that created them. Details: {type(error).__name__}: {error}"
        )
        st.stop()

    if similarity.shape != (len(movies), len(movies)):
        st.error("movies.pkl and similarity.pkl don't match. Re-run the notebook to save both again.")
        st.stop()

    labels = movie_labels(movies)
    select_col, button_col = st.columns([4, 1], vertical_alignment="bottom")
    with select_col:
        position = st.selectbox(
            "Choose a movie",
            options=range(len(movies)),
            format_func=labels.__getitem__,
            index=None,
            placeholder="Type to search the library...",
        )
    with button_col:
        clicked = st.button("Recommend", disabled=position is None, width="stretch")

    # Keep results on screen across reruns, but drop them when the selection changes.
    if clicked:
        st.session_state.shown_for = position

    if position is not None and st.session_state.get("shown_for") == position:
        results = recommend(position, movies, similarity)
        st.html(
            '<h2 class="section-title">Recommended for you</h2>'
            f'<p class="section-note">Because you picked {escape(str(movies.iloc[position].title))}</p>'
        )
        with st.spinner("Fetching posters..."):
            posters, warning = fetch_posters(results["movie_id"].tolist())
        if warning:
            st.warning(warning)
        render_carousel(results["title"].tolist(), posters)

    st.html(
        '<div class="attribution">This product uses the TMDB API but is not endorsed '
        "or certified by TMDB.</div>"
    )


if __name__ == "__main__":
    main()