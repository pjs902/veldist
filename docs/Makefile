# Minimal makefile for Sphinx documentation

SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = .
BUILDDIR      = _build

# Figure scripts that do not require live MCMC inference (fast: NumPy/SciPy/matplotlib)
FIG_IMAGES_QUICK = \
	images/fig_prior.png \
	images/fig_prior_gaussian_core.png \
	images/fig_gg_core.png \
	images/fig_projection.png \
	images/fig_design_matrix.png \
	images/fig_summary_metrics.png \
	images/fig_sigma3_rate.png

# Figure scripts that run live NUTS inference (JAX + NumPyro)
FIG_IMAGES_INF = \
	images/fig_deconvolution.png \
	images/fig_bimodal.png \
	images/fig_kin_maps.png \
	images/fig_2d_recovery.png \
	images/fig_gg_core_validation.png

.PHONY: help figures figures-quick html clean Makefile

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Regenerate all figures, including live MCMC runs (opt-in; takes several minutes)
figures: $(FIG_IMAGES_QUICK) $(FIG_IMAGES_INF)
	@echo "All figures generated."

# Regenerate only the fast, no-inference figures
figures-quick: $(FIG_IMAGES_QUICK)
	@echo "Quick figures generated."

images/fig_prior.png: fig_prior.py
	python $<

images/fig_prior_gaussian_core.png: fig_prior_gaussian_core.py
	python $<

images/fig_gg_core.png: fig_gg_core.py
	python $<

images/fig_projection.png: fig_projection.py
	python $<

images/fig_design_matrix.png: fig_design_matrix.py
	python $<

images/fig_summary_metrics.png: fig_summary_metrics.py
	python $<

images/fig_sigma3_rate.png: fig_sigma3_rate.py
	python $<

images/fig_deconvolution.png: fig_deconvolution.py
	python $<

images/fig_bimodal.png: fig_bimodal.py
	python $<

images/fig_kin_maps.png: fig_kin_maps.py
	python $<

images/fig_2d_recovery.png: fig_2d_recovery.py
	python $<

images/fig_gg_core_validation.png: fig_gg_core_validation.py
	python $<

# Build HTML docs using the committed PNGs in images/
html:
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Remove only Sphinx build artefacts (keeps committed PNGs in images/)
clean:
	@$(SPHINXBUILD) -M clean "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Prevent the catch-all rule from treating figure scripts as Sphinx targets
%.py: ;

# Catch-all for other Sphinx targets (latexpdf, etc.)
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
