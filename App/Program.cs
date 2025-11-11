namespace LinearRegressionPrediction.App;

internal static class Program
{
    // Таблица по варианту (1)
    private static readonly double[] _xVals = { 2.8, 2.2, 3.0, 3.5, 3.2, 3.7, 4.0, 4.8, 5.4, 6.1 };
    private static readonly double[] _yVals = { 6.7, 6.9, 7.2, 7.3, 8.4, 8.8, 9.1, 9.8, 10.6, 10.7 };
    
    // Прогнозы для модели
    private static readonly double[] _predictions = { 4.5 };

    private static void Main()
    {
        double[,] matrixSigns = new double[_xVals.Length, 1];
        for (int i = 0; i < _xVals.Length; i++) {
            matrixSigns[i, 0] = _xVals[i];
        }

        // Обучение
        double[] w = LinearRegression.Learn(matrixSigns, _yVals);
        Console.WriteLine($"w0={w[0]}, w1={w[1]}");

        // Прогноз для x = 4.5
        double pred = LinearRegression.Predict(w, _predictions);
        Console.WriteLine($"Predict = {pred}");

        // Расчет r2 для проверки
        double r2 = LinearRegression.R2(matrixSigns, _yVals, w);
        Console.WriteLine($"R^2 = {r2}");
    }
}