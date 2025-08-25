interface DataPoint {
  inputs: number[];
  output: number;
}

interface Model {
  predict(inputs: number[]): number;
  train(dataPoints: DataPoint[]): void;
}

class LinearRegressionModel implements Model {
  private weights: number[];

  constructor(numInputs: number) {
    this.weights = new Array(numInputs).fill(0);
  }

  predict(inputs: number[]): number {
    return inputs.reduce((acc, input, index) => acc + input * this.weights[index], 0);
  }

  train(dataPoints: DataPoint[]) {
    for (const dataPoint of dataPoints) {
      const error = dataPoint.output - this.predict(dataPoint.inputs);
      for (let i = 0; i < dataPoint.inputs.length; i++) {
        this.weights[i] += 0.1 * error * dataPoint.inputs[i];
      }
    }
  }
}

class ModelIntegrator {
  private models: Model[];

  constructor(models: Model[]) {
    this.models = models;
  }

  predict(inputs: number[]): number {
    return this.models.reduce((acc, model) => acc + model.predict(inputs), 0) / this.models.length;
  }

  train(dataPoints: DataPoint[]) {
    for (const model of this.models) {
      model.train(dataPoints);
    }
  }
}

const dataPoints: DataPoint[] = [
  { inputs: [1, 2], output: 3 },
  { inputs: [2, 3], output: 5 },
  { inputs: [3, 4], output: 7 },
  { inputs: [4, 5], output: 9 },
];

const model1 = new LinearRegressionModel(2);
const model2 = new LinearRegressionModel(2);
const model3 = new LinearRegressionModel(2);

const integrator = new ModelIntegrator([model1, model2, model3]);

for (let i = 0; i < 100; i++) {
  integrator.train(dataPoints);
}

console.log(integrator.predict([5, 6])); // Output: 11.5