/* Exercise public headers from a normal C caller, including cross-runtime reload. */
#include <xgboost/c_api.h>
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#define CALL(expr)                                           \
  do {                                                       \
    if ((expr) != 0) {                                       \
      fprintf(stderr, "%s: %s\n", #expr, XGBGetLastError()); \
      exit(2);                                               \
    }                                                        \
  } while (0)
int main(int argc, char** argv) {
  assert(argc == 4);
  int a, b, c;
  XGBoostVersion(&a, &b, &c);
  assert(a == 3 && b == 5 && c == 0);
  enum { N = 256, D = 5 };
  float x[N * D], y[N], w[N];
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < D; j++)
      x[i * D + j] = (i + j) % 13 == 0 ? NAN : (float)((i * (j + 7) + j * 3) % 17);
    y[i] = (i % 17 < 7 || i % 3 == 0);
    w[i] = 1 + i % 4;
  }
  DMatrixHandle d;
  CALL(XGDMatrixCreateFromMat(x, N, D, NAN, &d));
  CALL(XGDMatrixSetFloatInfo(d, "label", y, N));
  CALL(XGDMatrixSetFloatInfo(d, "weight", w, N));
  bst_ulong size = 0;
  CALL(XGDMatrixNumRow(d, &size));
  assert(size == N);
  CALL(XGDMatrixNumCol(d, &size));
  assert(size == D);
  const char* names[] = {"a", "b", "c", "d", "e"};
  CALL(XGDMatrixSetStrFeatureInfo(d, "feature_name", names, D));
  const char** copy;
  CALL(XGDMatrixGetStrFeatureInfo(d, "feature_name", &size, &copy));
  assert(size == D && !strcmp(copy[4], "e"));
  BoosterHandle h;
  CALL(XGBoosterCreate(&d, 1, &h));
  if (strcmp(argv[1], "load")) {
    if (!strcmp(argv[1], "multi:softprob")) CALL(XGBoosterSetParam(h, "num_class", "3"));
    CALL(XGBoosterSetParam(h, "objective", argv[1]));
    CALL(XGBoosterSetParams(
        h, "{\"params\":[[\"max_depth\",\"4\"],[\"eta\",\"0.25\"],[\"nthread\",\"1\"]]}"));
    for (int i = 0; i < 10; i++) CALL(XGBoosterUpdateOneIter(h, i, d));
    CALL(XGBoosterSaveModel(h, argv[2]));
  } else {
    CALL(XGBoosterLoadModel(h, argv[2]));
  }
  int rounds;
  CALL(XGBoosterBoostedRounds(h, &rounds));
  assert(rounds == 10);
  FILE* f = fopen(argv[3], "wb");
  assert(f);
  int modes[] = {0, 1, 2, 3, 4, 6};
  for (unsigned i = 0; i < sizeof(modes) / sizeof(*modes); i++) {
    char cfg[192];
    snprintf(cfg, sizeof(cfg),
             "{\"type\":%d,\"training\":false,\"iteration_begin\":0,\"iteration_end\":0,\"strict_"
             "shape\":true}",
             modes[i]);
    bst_ulong const* shape;
    bst_ulong ndim;
    float const* values;
    CALL(XGBoosterPredictFromDMatrix(h, d, cfg, &shape, &ndim, &values));
    assert(ndim >= 2 && ndim <= 4 && shape[0] == N);
    size_t count = 1;
    for (bst_ulong j = 0; j < ndim; j++) count *= shape[j];
    assert(fwrite(&ndim, 8, 1, f) == 1);
    assert(fwrite(shape, 8, ndim, f) == ndim);
    assert(fwrite(values, 4, count, f) == count);
  }
  fclose(f);
  CALL(XGBoosterFree(h));
  CALL(XGDMatrixFree(d));
  return 0;
}
