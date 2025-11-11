namespace LinearRegressionPrediction.App;

public static class LinearRegression
{
    // Обучение: находит коэффициенты w
    public static double[] Learn(double[,] x, double[] y)
    {
        int n = x.GetLength(0);
        int m = x.GetLength(1);

        double[,] matrix = new double[n, m + 1];
        for (int i = 0; i < n; i++) {
            matrix[i, 0] = 1.0;
            for (int j = 0; j < m; j++) {
                matrix[i, j + 1] = x[i, j];
            }
        }

        double[,] transA = Multiply(Transpose(matrix), matrix);
        double[] transFreeMembers = Multiply(Transpose(matrix), y);

        // Решение СЛАУ
        return SolveGaussian(transA, transFreeMembers);
    }

    // Предсказание по обученным ранее коэффициентам
    public static double Predict(double[] w, double[] features)
    {
        double sum = w[0];
        for (int j = 0; j < features.Length; j++) {
            sum += w[j + 1] * features[j];
        }
        return sum;
    }

    // Расчет R2
    public static double R2(double[,] X, double[] y, double[] w)
    {
        int n = y.Length;
        double mean = 0.0;
        for (int i = 0; i < n; i++) {
            mean += y[i];
        }
        mean /= n;

        double ssTot = 0.0, ssRes = 0.0;
        for (int i = 0; i < n; i++) {
            double yi = y[i];
            double yHat = Predict(w, new[] { X[i, 0] });
            ssTot += (yi - mean) * (yi - mean);
            ssRes += (yi - yHat) * (yi - yHat);
        }
        
        return 1.0 - ssRes / ssTot;
    }

    private static double[,] Transpose(double[,] a)
    {
        int n = a.GetLength(0), m = a.GetLength(1);
        double[,] T = new double[m, n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                T[j, i] = a[i, j];
            }
        }
        return T;
    }

    private static double[,] Multiply(double[,] a, double[,] b)
    {
        int n = a.GetLength(0), m = a.GetLength(1), p = b.GetLength(1);
        double[,] c = new double[n, p];
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < m; k++) {
                double aik = a[i, k];
                for (int j = 0; j < p; j++) {
                    c[i, j] += aik * b[k, j];
                }
            }
        }
        return c;
    }

    private static double[] Multiply(double[,] a, double[] x)
    {
        int n = a.GetLength(0), m = a.GetLength(1);
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            double s = 0;
            for (int j = 0; j < m; j++) {
                s += a[i, j] * x[j];
            }
            y[i] = s;
        }
        return y;
    }

    // Метод Гаусса
    private static double[] SolveGaussian(double[,] a, double[] b)
    {
        int n = b.Length;
        double[,] m = new double[n, n + 1];

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                m[i, j] = a[i, j];
            }
            m[i, n] = b[i];
        }

        for (int k = 0; k < n; k++) {
            int piv = k;
            double max = Math.Abs(m[k, k]);
            for (int i = k + 1; i < n; i++) {
                if (!(Math.Abs(m[i, k]) > max)) {
                    continue;
                }
                max = Math.Abs(m[i, k]);
                piv = i;
            }

            if (piv != k) {
                for (int j = k; j <= n; j++) {
                    (m[k, j], m[piv, j]) = (m[piv, j], m[k, j]);
                }
            }

            double diag = m[k, k];
            for (int j = k; j <= n; j++) {
                m[k, j] /= diag;
            }
            for (int i = 0; i < n; i++) {
                if (i == k) {
                    continue;
                }
                double factor = m[i, k];
                for (int j = k; j <= n; j++) {
                    m[i, j] -= factor * m[k, j];
                }
            }
        }

        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = m[i, n];
        }
        return x;
    }
}