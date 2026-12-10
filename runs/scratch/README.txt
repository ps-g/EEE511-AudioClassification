ResNet-50 trained from scratch on ESC-50 (5 official folds), run on ASU Sol.
Config: config/esc_resnet_scratch.json on the esc-resnet-scratch branch
(450 epochs, Adam lr 1e-4, weight decay 1e-3, batch 32, LR x0.1 at epochs 300 and 350).

fold1.log ... fold5.log   Per-epoch lines from each fold's training log:
                          "Epoch E/450 Loss:<train loss> Valid Acc:<held-out fold accuracy %>"
epochs.csv                Same data for all folds: fold, epoch, train_loss, val_acc

raw/                      Full Slurm output (gzipped). Besides the epoch lines this is
                          tqdm progress bars and library warnings.
  esc-resnet-scratch-66137149_{1,3,4,5}.out.gz   folds 1, 3, 4, 5
  esc-resnet-scratch-66218908_2.out.gz           fold 2 (rerun)
  esc-resnet-scratch-66137149_2_cancelled.out.gz first fold 2 run, cancelled by the
                                                 system at epoch 281; not used

Final-epoch accuracy (%): 74.25, 81.25, 77.75, 82.00, 74.50  (mean 77.95, SD 3.64)
