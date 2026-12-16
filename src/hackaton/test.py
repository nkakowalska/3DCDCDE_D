from evaluate import evaluate
import numpy as np

if __name__== "__main__":
  y_pred = np.array([[1,2,1,1,1],[1,0,2, 1,0]])
  y = np.array([[1,2,1,1,1],[1,1,2,0,1]])
  stats = evaluate(y, y_pred)
  print(stats)