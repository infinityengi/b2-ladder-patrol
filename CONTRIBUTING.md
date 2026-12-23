# Reproducing and publishing the project

Use the source checkout and the [README environment](README.md#try-it-on-a-cpu).
Add a regression case for each behavior change. Run `make lint`, `make test`,
`make verify` and `make demo`. CI runs on Python 3.10 and 3.12. GPU tests
are not evidence of a physical deployment; this project has no hardware adapter
that actuates the robot.

Keep recorded benchmarks immutable. For a new series record the world, seeds,
revision, image identifiers, settings, original exit codes and complete results.
Keep failures. Never replace a trial with footage or scores from another run.
Review asset rights before adding media. Exclude raw bags, model files,
workstation paths, credentials and simulator distributions.

## Preview and GitHub Pages

Open `index.html` locally. The page and clips work without a web service.
The deployment build copies only [listed assets](scripts/build_site.py) and
rewrites documentation links to the matching GitHub commit. To inspect a build
from a clone with the GitHub CLI configured:

```sh
python3 scripts/build_site.py _site --repo "$(gh repo view --json nameWithOwner --jq .nameWithOwner)" --revision "$(git rev-parse HEAD)"
```

Open `_site/index.html` in a browser or serve `_site` on loopback with an
HTTP server that supports byte ranges for video seeking. Use a new output
folder for each build; existing folders are refused to prevent stale files
being published.

**Private review:** leave Pages disabled. A private repository does not by
itself guarantee a private site. Check the author, full history, access settings,
CI results, media and credits before changing repository visibility.

**After an explicit public release decision:** choose **Settings → Pages →
GitHub Actions**, then **Actions → Publish project site → Run workflow** on
`main`. This is manual only. It skips private repositories and other branches.
Verify the deployment URL signed out, including videos, figures, dataset and
commit-specific links. Add that verified URL to the repository's About field.
See [GitHub's publishing-source guidance](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).
