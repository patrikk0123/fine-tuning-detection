from cyclopts import App

import fine_tuning_detection
from model_provenance import app as model_provenance_app
from mother import app as mother_app
from origin_tracer import app as origin_tracer_app
from similarity import app as similarity_app

app = App(version=fine_tuning_detection.__version__)

app.command(similarity_app)
app.command(mother_app)
app.command(origin_tracer_app)
app.command(model_provenance_app)


if __name__ == "__main__":
    app()
