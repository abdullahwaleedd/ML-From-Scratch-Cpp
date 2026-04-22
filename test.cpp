#include <iostream>
using namespace std;

// Hypothesis function: h(x) = theta0 + theta1 * x
double predict(double x, double theta0, double theta1) {
    return theta0 + theta1 * x;
} //O(1)


// Cost Function (MSE)
double computeCost(double x[], double y[], int m, double theta0, double theta1) {
    double cost = 0;         

    for (int i = 0; i < m; i++) {
        double h = predict(x[i], theta0, theta1);
        double error = h - y[i];
        cost += error * error;
    }

    return cost / (2 * m);
}
//O(m)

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

        // simultaneous update
        theta0 = temp0;
        theta1 = temp1;

        // print cost every 100 iterations
        if (it % 100 == 0) {
            cout << "Iteration " << it
                 << " Cost: " << computeCost(x, y, m, theta0, theta1)
                 << endl;
        }
    }
}
// O(T*m) T==> 1000

int main() {
    double x[] = {1, 2, 3, 4};
    double y[] = {2, 4, 6, 8};
    int m = 4;

    double theta0 = 0;
    double theta1 = 0;

    double alpha = 0.01;
    int iterations = 1000;

    gradientDescent(x, y, m, theta0, theta1, alpha, iterations);

    cout << "\nFinal Parameters:\n";
    cout << "theta0 = " << theta0 << endl;
    cout << "theta1 = " << theta1 << endl;

    double test = 5;
    cout << "Prediction for x=5: " << predict(test, theta0, theta1) << endl;

    return 0;
}
// if multi features --> O(T*M*N) N-> num of features 