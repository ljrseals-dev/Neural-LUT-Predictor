# Neural LUT research scope

The neural model accepts reference and target images through separate encoders and predicts a 3D LUT. The included synthetic dataset selects distinct source images, applies known channel-wise affine transformations to the target, and returns the inverse channel transform as a known LUT target.

This controlled objective verifies data plumbing and differentiable LUT application. It does not teach historical film stocks, DeOldify colorization, motion consistency, artistic intent, or generalization to real footage. The training helper uses a deterministic train/validation index split. Real training requires a licensed paired dataset, source-identity leakage controls, reproducible configurations, and independent evaluation.
