#RegrLinPlot is a function for linear regression using least squares technique with two variables and plot data with the adjusted line.
#By: Esteban Alfaro
#September 2026

import numpy as np
import matplotlib.pyplot as plt

# RegreLin: given two variables (x) and (y), exist a straight line defined as y = mx + b, that reduce at minimum the Euclidean distance to all cartesian coordinates (x,y). 
# The function return the slope (m) and the y-axis intercept (b) of the straight line. The determination coefficient (r2) is also returned by the function. A figure with the scattered data and the adjusted line is also returned.

def RegreLinPlot(x, y): 
# input: cartesian x- and y- coordinates in the plane
# output: slope (pend), intercept (inter), determination coefficient (r2), figure

    meanx = np.mean(x)
    meany = np.mean(y)
    sumy = np.sum(y)
    
    sum_num_pend = 0
    sum_den_pend = 0
    sum_y_sq = 0
    sum_xy = 0

    nData = x.shape[0]

    for i in range(nData):
        sum_num_pend = ((x[i] - meanx) * (y[i] - meany)) + sum_num_pend
        sum_den_pend = pow((x[i] - meanx), 2) + sum_den_pend
        sum_y_sq = pow(y[i], 2) + sum_y_sq
        sum_xy = (x[i] * y[i]) + sum_xy

    pend = sum_num_pend / sum_den_pend # slope (m)
    inter = meany - (pend * meanx) # y-axis intercept (b)
    sse = sum_y_sq - (inter * sumy) - (pend * sum_xy) # sum of total residuals
    sst = sum_y_sq - (pow(sumy, 2) / nData) # total variation
    r2 = 1 - (sse / sst) # determination coefficient (r2)

    #plot

    yPred = [] #y-calculated
    for i in range(nData):
        yPred.append(pend*(x[i])+inter)

    plt.scatter(x, y, color='blue')
    plt.plot(x, yPred, linewidth=1.5, color='red')
    plt.show()
    plt.close()
    
    return pend, inter, r2
