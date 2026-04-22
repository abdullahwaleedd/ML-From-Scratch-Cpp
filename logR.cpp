#include <iostream>
#include <cmath>
using namespace std;

// Sigmoid Function
double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

// Prediction
double predict(double x, double theta0, double theta1) {
    return sigmoid(theta0 + theta1 * x);
}

// Cost Function (Log Loss)
double computeCost(double x[], double y[], int m, double theta0, double theta1) {
    double cost = 0;

    for (int i = 0; i < m; i++) {
        double h = predict(x[i], theta0, theta1);

        cost += y[i] * log(h) + (1 - y[i]) * log(1 - h);    
    }

    return -cost / m;
}

// Gradient Descent
void gradientDescent(double x[], double y[], int m,
                     double &theta0, double &theta1,
                     double alpha, int iterations) {

    for (int it = 0; it < iterations; it++) {
        double sum0 = 0;
        double sum1 = 0;

        for (int i = 0; i < m; i++) {
            double h = predict(x[i], theta0, theta1);
            double error = h - y[i];

            sum0 += error;
            sum1 += error * x[i];
        }

        double temp0 = theta0 - alpha * (1.0 / m) * sum0;
        double temp1 = theta1 - alpha * (1.0 / m) * sum1;

        theta0 = temp0;
        theta1 = temp1;

        if (it % 100 == 0) {
            cout << "Iteration " << it
                 << " Cost: " << computeCost(x, y, m, theta0, theta1)
                 << endl;
        }
    }
}

int main() {
    double x[] = {1, 2, 3, 4};
    double y[] = {0, 0, 1, 1}; // classification
    int m = 4;

    double theta0 = 0;
    double theta1 = 0;

    double alpha = 0.1;
    int iterations = 1000;

    gradientDescent(x, y, m, theta0, theta1, alpha, iterations);

    cout << "\nFinal theta0: " << theta0 << endl;
    cout << "Final theta1: " << theta1 << endl;

    double test = 1.5;
    double prob = predict(test, theta0, theta1);

    cout << "Prediction probability: " << prob << endl;
    cout << "Class: " << (prob >= 0.5 ? 1 : 0) << endl;

    return 0;
}