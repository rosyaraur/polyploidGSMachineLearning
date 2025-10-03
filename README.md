

  <h1> Python project Polyploid genetics : Genomic Prediction - additive and machine learning methods</h1>

  <div class="section">
    <h2>1. Trait Simulation</h2>
    <ul>
      <li>Simulated 10,000 SNPs for 5,000 individuals using tetraploid dosage (0–4).</li>
      <li>Encoded additive and dominance genotype matrices.</li>
      <li>Simulated traits under three architectures:
        <ul>
          <li>Additive only</li>
          <li>Additive + dominance</li>
          <li>Pure epistasis (pairwise SNP × SNP interactions)</li>
        </ul>
      </li>
      <li>Added environmental noise to achieve target heritability (e.g., \( h^2 = 0.65 \)).</li>
    </ul>
  </div>

  <div class="section">
    <h2>2. Modeling Approaches</h2>
    <ul>
      <li><strong>Linear Models:</strong> GBLUP and RKHS (kernel-based).</li>
      <li><strong>Nonlinear Models:</strong> Neural Network, Random Forest, Gradient Boosting.</li>
      <li><strong>Ensemble Model:</strong> Combined predictions from all models using Ridge regression.</li>
    </ul>
  </div>

  <div class="section">
    <h2>3. QTL Recovery Benchmarking</h2>
    <ul>
      <li>Compared estimated SNP effects or feature importance to known QTLs.</li>
      <li>Ranked SNPs and computed precision and recall for top 100 SNPs.</li>
      <li>Generated precision curves across top N ranks.</li>
      <li>Used SHAP and permutation importance for interpretability.</li>
    </ul>
  </div>

  <div class="section">
    <h2>4. Overfitting Diagnostics</h2>
    <ul>
      <li>Compared train vs test R².</li>
      <li>Performed K-fold cross-validation (mean ± std).</li>
      <li>Conducted permutation testing with shuffled phenotype labels.</li>
      <li>Plotted learning curves for all models.</li>
      <li>Assessed feature importance stability across folds and bootstraps.</li>
    </ul>
  </div>

  <div class="section">
    <h2>5. SHAP-Based Interpretability</h2>
    <ul>
      <li>Computed SHAP values for Random Forest and Gradient Boosting.</li>
      <li>Assessed mean absolute importance and QTL recovery.</li>
      <li>Visualized SHAP summary plots for top features.</li>
    </ul>
  </div>

  <div class="section">
    <h2>6. Ensemble Modeling</h2>
    <ul>
      <li>Stacked predictions from NN, RF, GBM, RKHS, and GBLUP.</li>
      <li>Trained Ridge regression on stacked outputs.</li>
      <li>Ensemble showed higher test R², lower overfitting, and more stable performance.</li>
    </ul>
  </div>

  <div class="section">
    <h2>7. Bootstrap Analysis</h2>
    <ul>
      <li>Performed bootstrap resampling with out-of-bag evaluation.</li>
      <li>Estimated R² distribution and model stability.</li>
      <li>Visualized bootstrap histograms for ensemble and tree models.</li>
    </ul>
  </div>

  <div class="section">
    <h2>8. New Genotype Prediction</h2>
    <ul>
      <li>Simulated 30 new individuals with tetraploid SNPs.</li>
      <li>Encoded additive and dominance matrices.</li>
      <li>Predicted trait values using individual models and the ensemble.</li>
      <li>Output: predicted trait values for each new genotype.</li>
    </ul>
  </div>

</body>
</html>
