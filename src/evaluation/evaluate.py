import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# helper functions for the evaluate function:
def conf_matrix(y_true, y_pred, labels=None, plot=True, norm="true"):
  """Getting the true positive, false positive, false negative
  and true negative values from the confusion matrix."""
  if labels is None:
    labels = np.union1d(y_true, y_pred)
  cm = confusion_matrix(y_true.flatten(), y_pred.flatten(), labels=labels)
  # Display the confusion matrix
  if plot:
    ConfusionMatrixDisplay.from_predictions(y_true.flatten(), y_pred.flatten(), normalize=norm).plot()
    plt.show()
  # accuracy per class
  tp = np.diag(cm)
  fp = cm.sum(axis=0) - tp #sum columns
  fn = cm.sum(axis=1) - tp #sum rows
  tn = np.full(len(tp), cm.sum()) - tp - fp - fn
  return tp, fp, fn, tn

def macc(tp, fp, fn, tn):
  acc = ( tp + tn ) / ( tp + tn + fp + fn )
  acc_over_change = acc[1:]
  # mean accuracy
  macc = np.mean(acc_over_change)
  return macc

def iou_per_class(tp, fp, fn):
  """Calculate the intersection over union per class"""
  # iou = (TP) / (TP + FP + FN) (Thesis - de Gelis, Eqn 2.5)
  iou = (tp)/(tp + fp + fn + 1e-8)
  return iou # index is the label

def miou_over_change(iou):
  """Calcualte the mean intersection over union (mIoU)
  for the change classes"""
  # unchanged is class 0 in the datasets
  iou_change = iou[1:] 
  miou = np.mean(iou_change)
  return miou

# Evaluation function
def evaluate(y_true, y_pred, plot=True, norm="true"):
  """Evaluate the model. 
  
  Parameters
  ==========
  - y_true: 
    the ground truth value 
  - y_pred:
    the predictions form the model
  - plot: bool
    if True the confusion matrix is displayed
  """
  y_true = np.asarray(y_true)
  y_pred = np.asarray(y_pred)
  stats = {}
  tp, fp, fn, tn = conf_matrix(y_true, y_pred, labels=None, plot=plot, norm=norm)
  m_acc = macc(tp, fp, fn, tn)
  iou = iou_per_class(tp, fp, fn)
  miou = miou_over_change(iou)
  stats["mean accuracy"] = m_acc
  stats["IoU per class"] = iou
  stats["mean IoU per change class"] = miou
  return stats


if __name__== "__main__":

  # Test:
  y_pred = np.array([[1,2,1,1,1],[1,0,2, 1,0]])
  y = np.array([[1,2,1,1,1],[1,1,2,0,1]])
  stats = evaluate(y, y_pred)
  print(stats)
