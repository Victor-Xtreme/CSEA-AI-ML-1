## Phase 1 — Dataset preparation
In progress

Data acquisition → preprocessing → DataLoader

Objective: Turn the two raw image collections into clean, consistently formatted datasets suitable for training.
- Complete
   Download 100 Grumpy Cat images.
- Complete
   Download 250 Russian Blue images.
- Complete
   Store the datasets in separate folders.
- Complete
   Inspect images for corruption, duplicates and unsuitable samples.
- Complete
   Neutralize filenames and remove unnecessary metadata.
- Complete
   Resize/crop and normalize images.
- Complete
   Create training/testing splits.
- Complete
   Implement PyTorch Dataset and DataLoader.
Completion criteria: We can load batches of correctly formatted, independently sampled images from both domains.

## Phase 2 — Model implementation
Started

Architecture → losses → model integration

Objective: Implement CycleGAN ourselves, understanding what each component does.
- Implement the two generators (A → B and B → A).
- Implement the two PatchGAN discriminators.
- Implement adversarial loss.
- Implement cycle-consistency loss.
- Implement identity loss.
- Implement the replay buffer.
- Combine everything into the CycleGAN training model.
- Write basic shape and forward-pass tests.
Completion criteria: All four networks perform forward passes, all losses calculate correctly, and gradients propagate through the complete training system.

## Phase 3 — Training
Not started

Training loop → optimization → checkpoints

Objective: Train the model and observe whether it actually learns the desired transformations.
- Implement the training loop.
- Configure optimizers and learning-rate scheduling.
- Train generators and discriminators alternately.
- Track individual losses.
- Save checkpoints.
- Generate sample translations at regular intervals.
- Monitor training stability and adjust hyperparameters.
Completion criteria: We have a trained model that produces recognizable domain transformations, with reproducible checkpoints.

## Phase 4 — Evaluation and inference
Not started

Testing → visualization → final deliverable

Objective: Evaluate the model independently of training and make it usable.
- Test on images excluded from training.
- Generate Russian Blue → grumpy-looking cat translations.
- Generate grumpy-looking cat → Russian Blue translations.
- Compare original and translated images.
- Evaluate visual quality and failure cases.
- Implement a simple inference script.
- Document the architecture, training process and results.
Completion criteria: We can provide an image and obtain a translation, demonstrate results in both directions, and explain the system's architecture and limitations.