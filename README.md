# Jeffrey Morais — Portfolio

Personal scientific and engineering portfolio built with [Hugo](https://gohugo.io/) and Wowchemy v5, deployed on Netlify at [jeffreymorais.netlify.app](https://jeffreymorais.netlify.app/).

## Structure

- `config/_default/` — Hugo, navigation, appearance, and module settings
- `content/_index.md` — Homepage landing sections (`About`, `Work`, `Publications`, `Talks`, `Research`, `Fellowships`, `Notes`, colophon)
- `content/authors/admin/_index.md` — Biography, social links, interests, education, and skills
- `content/project/` — Engineering and computational physics projects with self-hosted PDFs and technical dossiers
- `content/publication/` — Published paper and M.Sc. thesis records with BibTeX citations
- `content/event/` — Conference and workshop presentations
- `assets/scss/custom.scss` — Custom dark frosted-glass styling, typography, responsive layout, and animations
- `layouts/partials/hooks/` — `head-end` and `body-end` hooks (smooth momentum scroll, Velvet UI Signature Web Audio feedback, ambient canvas, quick-preview drawer, filter tabs)
- `static/uploads/` — Industry and Academic CVs

## Build

Requires Hugo Extended `0.111.3` (pinned in `netlify.toml` for Wowchemy v5 compatibility):

```bash
hugo --gc --minify
```

## Companion Site

Creative simulations, procedural generation studies, and interactive artwork live separately at [ichor.pages.dev](https://ichor.pages.dev/).
