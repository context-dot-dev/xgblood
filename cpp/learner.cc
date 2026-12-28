#include "bridge.h"

#include <xgboost/feature_map.h>
#include <xgboost/gbm.h>
#include <xgboost/json.h>
#include <xgboost/metric.h>
#include <xgboost/objective.h>

#include <numeric>

#include "src/common/api_entry.h"
#include "src/data/cat_container.h"
#include "src/data/simple_dmatrix.h"
#ifdef XGBOOST_USE_CUDA
#include "../cuda/private.h"
#include "src/data/ellpack_page.h"
#endif
#include "src/data/proxy_dmatrix.h"

extern "C" int xgblood_batch_info(void*, void*, uint32_t*, float const**);

namespace xgboost {
Learner::~Learner() = default;

namespace blood {
#ifdef XGBOOST_USE_SYCL
void SubmitHostUpdate(DeviceOrd, std::function<void()>);
#endif
using std::string;
using std::vector;

vector<char const*> Pointers(vector<string> const& values) {
  vector<char const*> ptrs;
  for (auto const& s : values) ptrs.push_back(s.c_str());
  return ptrs;
}

vector<string> Strings(char const** ptrs, bst_ulong n) {
  return n ? vector<string>(ptrs, ptrs + n) : vector<string>{};
}

class BoosterImpl final : public Learner {
  BoosterHandle handle_;
  CatContainer cats_;
  bool initialized_{false}, linear_{false}, example_logistic_{false};
  size_t targets_;
#ifdef XGBOOST_USE_CUDA
  HostDeviceVector<float> training_margins_;
  void StageRows(Mat const& d) {
    if (!d->PageExists<SparsePage>()) return;
    for (auto const& page : d->GetBatches<SparsePage>(&ctx_)) {
      page.data.SetDevice(ctx_.Device());
      page.data.ConstDevicePointer();
    }
  }
  void SetDevice(string const& device) {
    ctx_.UpdateAllowUnknown(Args{{"device", device}});
    training_margins_.SetDevice(ctx_.Device());
    if (ctx_.IsCUDA() && !linear_) LOG(DEBUG) << "[GPU Hist]: Configure " << device;
  }
#endif
  bool Initialized() const { return initialized_ || BoostedRounds() > 0; }

  void SetInfo(char const* key, vector<string> const& values) {
    auto ptrs = Pointers(values);
    Check(__real_XGBoosterSetStrFeatureInfo(handle_, key, ptrs.data(), ptrs.size()));
  }
  void GetInfo(char const* key, vector<string>* dst) const {
    char const** names;
    bst_ulong n;
    Check(__real_XGBoosterGetStrFeatureInfo(handle_, key, &n, &names));
    *dst = Strings(names, n);
  }

 public:
  explicit BoosterImpl(BoosterHandle handle, size_t targets = 0)
      : handle_{handle}, targets_{targets} {
    ctx_.Rng().seed(ctx_.seed);
  }
  ~BoosterImpl() override { __real_XGBoosterFree(handle_); }
  BoosterHandle Handle() const { return handle_; }

  void Configure(Args const& args) override {
    if (args.empty()) return;
    Json cfg{Object{}};
    vector<Json> params;
    auto append = [&](string const& key, string const& value) {
#ifdef XGBOOST_USE_SYCL
      if (key == "device" && value.rfind("sycl", 0) == 0) {
        ctx_.UpdateAllowUnknown(Args{{key, value}});
        CHECK(!ctx_.IsSyclGPU()) << "The Blood updater requires a SYCL CPU device";
        return;
      }
      if (key == "device") ctx_.UpdateAllowUnknown(Args{{key, value}});
      if (key == "updater" && value == "grow_quantile_histmaker_sycl") {
        params.emplace_back(Array{vector<Json>{Json{String{key}}, Json{String{"grow_quantile_histmaker"}}}});
        return;
      }
#endif
      params.emplace_back(Array{vector<Json>{Json{String{key}}, Json{String{value}}}});
    };
    auto seed = ctx_.seed;
    auto linear = linear_;
    auto example_logistic = example_logistic_;
    for (auto const& [key, value] : args) {
      if (key == "booster") linear = value == "gblinear";
      if (key == "verbosity") ConsoleLogger::Configure({{key, value}});
    }
    for (auto const& [key, value] : args) {
      if (key.find_first_of(" \t\r\n") != string::npos) {
        throw dmlc::Error("\"" + key + "\" contains whitespace");
      }
      if (key == "booster" && value == "gblinear") {
        LOG(WARNING) << "`booster=gblinear` is deprecated";
      }
      if (linear && (key == "max_depth" || key == "max_bin" || key == "num_parallel_tree" ||
                     key == "max_leaves" || key == "tree_method")) {
        LOG(WARNING) << "Parameters: { \"" << key << "\" } are not used.";
        continue;
      }
      if (key == "objective" && value.rfind("multi:", 0) == 0) {
        CHECK_LE(targets_, 1) << "Multi-label multi-class classification is not supported";
      }
      if (key == "objective") {
        example_logistic = value == "mylogistic";
        append(key, example_logistic ? "binary:logistic" : value);
      } else if (key == "seed" || key == "random_state") {
        size_t end;
        seed = std::stoll(value, &end);
        CHECK_EQ(end, value.size());
        append(key, std::to_string(static_cast<uint32_t>(seed)));
      } else {
        append(key, value);
      }
    }
    cfg["params"] = Array{std::move(params)};
    Check(__real_XGBoosterSetParams(handle_, Json::Dump(cfg).c_str()));
    linear_ = linear;
#ifdef XGBOOST_USE_CUDA
    for (auto const& [key, value] : args)
      if (key == "device") SetDevice(value);
#endif
    example_logistic_ = example_logistic;
    if (ctx_.seed != seed) {
      ctx_.seed = seed;
      ctx_.Rng().seed(seed);
    }
  }

  void UpdateOneIter(int32_t iter, Mat train) override {
    Sync(train.get());
#ifdef XGBOOST_USE_CUDA
    if (ctx_.IsCUDA() && !linear_ && BoostedRounds()) {
      float const* values;
      bst_ulong size;
      Check(xgblood_cuda_margins(handle_, Native(train.get()), &values, &size));
      if (!size) StageRows(train);
    }
#endif
#ifdef XGBOOST_USE_SYCL
    if (ctx_.IsSycl()) {
      auto matrix = Native(train.get());
      SubmitHostUpdate(ctx_.Device(), [=] { Check(__real_XGBoosterUpdateOneIter(handle_, iter, matrix)); });
    } else
#endif
    {
      Check(__real_XGBoosterUpdateOneIter(handle_, iter, Native(train.get())));
    }
    if (dynamic_cast<data::SimpleDMatrix*>(train.get()) && !XGCommunicatorIsDistributed()) {
      uint32_t bins;
      float const* hess;
      Check(xgblood_batch_info(handle_, Native(train.get()), &bins, &hess));
      if (bins) {
        auto max_bin = static_cast<bst_bin_t>(bins & 0x7fffffff);
        vector<float> curvature;
        if (hess) curvature.assign(hess, hess + train->Info().num_row_);
        auto batch = bins >> 31 ? BatchParam{max_bin, common::Span<float const>{curvature}, hess != nullptr}
                                : BatchParam{max_bin, 0.2};
#ifdef XGBOOST_USE_CUDA
        if (ctx_.IsCUDA()) {
          train->GetBatches<EllpackPage>(&ctx_, batch);
          float const* values;
          bst_ulong size;
          Check(xgblood_cuda_margins(handle_, Native(train.get()), &values, &size));
          training_margins_.Resize(size);
          if (size) {
            std::copy_n(values, size, training_margins_.HostVector().begin());
            training_margins_.DevicePointer();
          }
        } else
#endif
        train->GetBatches<GHistIndexMatrix>(&ctx_, batch);
      }
    }
    if (!train->Info().num_row_ && XGCommunicatorIsDistributed()) {
      train->Info().labels.Reshape(0, Groups());
    }
  }

  void BoostOneIter(int32_t iter, Mat train, GradientContainer* gp) override {
    CHECK(!gp->HasValueGrad()) << "Custom objectives must supply full-dimensional gradients.";
    Sync(train.get());
    vector<float> grad, hess;
    for (auto const& pair : gp->gpair.Data()->ConstHostVector()) {
      grad.push_back(pair.GetGrad());
      hess.push_back(pair.GetHess());
    }
    auto desc = [&](vector<float> const& values) {
      return "{\"typestr\":\"<f4\",\"version\":3,\"data\":[" +
             std::to_string(reinterpret_cast<uintptr_t>(values.data())) + ",true],\"shape\":[" +
             std::to_string(gp->gpair.Shape(0)) + "," + std::to_string(gp->gpair.Shape(1)) + "]}";
    };
    Check(__real_XGBoosterTrainOneIter(handle_, Native(train.get()), iter, desc(grad).c_str(),
                                       desc(hess).c_str()));
  }

  string EvalOneIter(int iter, vector<Mat> const& sets, vector<string> const& names) override {
    CHECK_EQ(sets.size(), names.size());
    auto ptrs = Pointers(names);
    vector<DMatrixHandle> mats;
    for (auto const& d : sets) {
      Sync(d.get());
      mats.push_back(Native(d.get()));
    }
    char const* result;
    Check(__real_XGBoosterEvalOneIter(handle_, iter, mats.data(), ptrs.data(), sets.size(), &result));
    return result;
  }

  vector<bst_ulong> Predict(Mat d, bool margin, HostDeviceVector<float>* dst, bst_layer_t begin,
                            bst_layer_t end, bool training, bool leaf, bool contrib, bool approx,
                            bool interactions, bool strict) override {
    if (!Initialized()) {
      CHECK(training) << "Model has not been initialized";
      Json cfg;
      SaveConfig(&cfg);
      auto& model = cfg["learner"]["learner_model_param"];
      if (get<String>(model["boost_from_average"]) == "1") {
        Check(__real_XGBoosterSetParam(handle_, "base_score", "0.5"));
      }
      initialized_ = true;
    }
    CHECK_LE(int(leaf) + int(contrib) + int(interactions), 1)
        << "Perform one kind of prediction at a time.";
    CHECK(!(interactions && approx))
        << "Approximate feature interactions are deprecated and no longer supported.";
    if (d->Info().base_margin_.Size()) Sync(d.get());
#ifdef XGBOOST_USE_CUDA
    CHECK(!ctx_.IsCUDA() || !approx || !(contrib || interactions))
        << "Approximate contributions are not supported on CUDA";
    if (ctx_.IsCUDA()) StageRows(d);
#endif
    auto type = leaf ? 6 : interactions ? 4 : contrib ? (approx ? 3 : 2) : int(margin);
    Json cfg{Object{}};
    cfg["type"] = Integer{type};
    cfg["training"] = Boolean{training};
    cfg["iteration_begin"] = Integer{begin};
    cfg["iteration_end"] = Integer{end};
    cfg["strict_shape"] = Boolean{strict};
    bst_ulong const* shape;
    bst_ulong dim;
    float const* data;
    Check(__real_XGBoosterPredictFromDMatrix(handle_, Native(d.get()), Json::Dump(cfg).c_str(),
                                            &shape, &dim, &data));
    auto n = std::accumulate(shape, shape + dim, bst_ulong{1}, std::multiplies<>{});
    dst->HostVector().resize(n);
    std::copy_n(data, n, dst->HostVector().begin());
#ifdef XGBOOST_USE_CUDA
    dst->SetDevice(ctx_.Device());
    if (ctx_.IsCUDA()) dst->DevicePointer();
#endif
    return {shape, shape + dim};
  }

  vector<bst_ulong> InplacePredict(Mat input, PredictionType type, float missing,
                                   HostDeviceVector<float>** predictions,
                                   bst_layer_t begin, bst_layer_t end, bool strict) override {
    CHECK(input && predictions);
    CHECK(dynamic_cast<data::DMatrixProxy*>(input.get())) << "Inplace prediction requires a proxy";
    CHECK(type == PredictionType::kValue || type == PredictionType::kMargin);
    thread_local HostDeviceVector<float> buffer;
    if (!std::isnan(missing)) {
      auto handle = Native(input.get());
      bst_ulong count;
      Check(__real_XGDMatrixNumNonMissing(handle, &count));
      auto rows = input->Info().num_row_, cols = input->Info().num_col_;
      vector<bst_ulong> offsets(rows + 1);
      vector<unsigned> indices(count);
      vector<float> values(count), dense(rows * cols, NAN);
      Check(__real_XGDMatrixGetDataAsCSR(handle, "{}", offsets.data(), indices.data(), values.data()));
      for (bst_ulong i = 0; i < rows; ++i)
        for (bst_ulong j = offsets[i]; j < offsets[i + 1]; ++j)
          dense[i * cols + indices[j]] = values[j];
      DMatrixHandle data;
      Check(__real_XGDMatrixCreateFromMat_omp(dense.data(), rows, cols, missing, &data, 1));
      auto copy = AdoptMatrix(data, false);
      copy->Info().base_margin_.Reshape(input->Info().base_margin_.Shape());
      copy->Info().base_margin_.Data()->Copy(*input->Info().base_margin_.Data());
      input = std::move(copy);
    }
    auto shape = Predict(input, type == PredictionType::kMargin, &buffer, begin, end,
                         false, false, false, false, false, strict);
    *predictions = &buffer;
    return shape;
  }

  void CalcFeatureScore(string const& kind, common::Span<int32_t const> trees,
                        vector<bst_feature_t>* features, vector<float>* scores) override {
    Json config{Object{}};
    config["importance_type"] = String{kind};
    vector<Json> indices;
    for (int t : trees) indices.emplace_back(Integer{t});
    config["tree_idx"] = Array{std::move(indices)};
    vector<string> names;
    GetFeatureNames(&names);
    bst_ulong n, dim;
    bst_ulong const* shape;
    float const* data;
    char const** labels;
    Check(__real_XGBoosterFeatureScore(handle_, Json::Dump(config).c_str(), &n, &labels, &dim,
                                       &shape, &data));
    features->resize(n);
    for (size_t i = 0; i < n; ++i) {
      auto it = std::find(names.begin(), names.end(), labels[i]);
      (*features)[i] = it != names.end() ? it - names.begin() : std::stoul(labels[i] + 1);
    }
    scores->resize(std::accumulate(shape, shape + dim, bst_ulong{1}, std::multiplies<>{}));
    std::copy_n(data, scores->size(), scores->data());
  }

  int32_t BoostedRounds() const override {
    int n;
    Check(__real_XGBoosterBoostedRounds(handle_, &n));
    return n;
  }
  uint32_t Groups() const override {
    CHECK(Initialized()) << "Model has not been initialized";
    Json cfg;
    SaveConfig(&cfg);
    auto& params = cfg["learner"]["learner_model_param"];
    return std::max(std::stoul(get<String>(params["num_class"])),
                    std::stoul(get<String>(params["num_target"])));
  }

  void LoadModel(Json const& model) override {
    auto bytes = Json::Dump(model);
    Check(__real_XGBoosterLoadModelFromBuffer(handle_, bytes.data(), bytes.size()));
    initialized_ = true;
  }
  void SaveModel(Json* out) const override {
    CHECK(Initialized()) << "Model has not been initialized";
    bst_ulong n;
    char const* bytes;
    Check(__real_XGBoosterSaveModelToBuffer(handle_, R"({"format":"ubj"})", &n, &bytes));
    *out = Json::Load({bytes, n}, std::ios::binary);
  }
  void Load(dmlc::Stream* stream) override {
    string bytes;
    char buf[8192];
    while (size_t n = stream->Read(buf, sizeof(buf))) bytes.append(buf, n);
    auto doc = Json::Load(StringView{bytes}, std::ios::binary);
    if (!get<Object>(doc).count("RNG")) {
      if (!IsA<Null>(doc["Model"])) LoadModel(doc["Model"]);
      LoadConfig(doc["Config"]);
      return;
    }
    auto& learner = doc["Config"]["learner"];
    auto& generic = learner["generic_param"];
    auto seed = std::stoll(get<String>(generic["seed"]));
    generic["seed"] = String{std::to_string(static_cast<uint32_t>(seed))};
    auto example = get<String>(learner["objective"]["name"]) == "mylogistic";
    if (example) {
      learner["objective"]["name"] = String{"binary:logistic"};
      learner["learner_train_param"]["objective"] = String{"binary:logistic"};
    }
    auto linear = get<String>(learner["learner_train_param"]["booster"]) == "gblinear";
#ifdef XGBOOST_USE_CUDA
    auto device = get<String>(generic["device"]);
#endif
    doc["Model"] = String{Json::Dump(doc["Model"])};
    doc["Config"] = String{Json::Dump(doc["Config"])};
    auto snapshot = Json::Dump(doc);
    Check(__real_XGBoosterUnserializeFromBuffer(handle_, snapshot.data(), snapshot.size()));
    ctx_.seed = seed;
    ctx_.Rng().seed(seed);
    initialized_ = true;
    example_logistic_ = example;
    linear_ = linear;
#ifdef XGBOOST_USE_CUDA
    SetDevice(device);
#endif
  }
  void Save(dmlc::Stream* stream) const override {
    Json doc{Object{}};
    doc["Model"] = Null{};
    if (Initialized()) {
      bst_ulong n;
      char const* state;
      Check(__real_XGBoosterSerializeToBuffer(handle_, &n, &state));
      doc = Json::Load({state, n});
      SaveModel(&doc["Model"]);
    }
    SaveConfig(&doc["Config"]);
    string bytes;
    Json::Dump(doc, &bytes, std::ios::binary);
    stream->Write(bytes.data(), bytes.size());
  }
  void LoadConfig(Json const& cfg) override {
    auto copy = Json::Load(Json::Dump(cfg));
    auto& learner = copy["learner"];
    auto& generic = learner["generic_param"];
    example_logistic_ = get<String>(learner["objective"]["name"]) == "mylogistic";
    if (example_logistic_) {
      learner["objective"]["name"] = String{"binary:logistic"};
      learner["learner_train_param"]["objective"] = String{"binary:logistic"};
    }
    auto seed = std::stoll(get<String>(generic["seed"]));
    generic["seed"] = String{std::to_string(static_cast<uint32_t>(seed))};
    Check(__real_XGBoosterLoadJsonConfig(handle_, Json::Dump(copy).c_str()));
    ctx_.seed = seed;
    ctx_.Rng().seed(seed);
#ifdef XGBOOST_USE_CUDA
    SetDevice(get<String>(generic["device"]));
#endif
    auto& model = learner["learner_model_param"];
    if (!Initialized() && get<String>(model["boost_from_average"]) == "0") {
      Check(__real_XGBoosterSetParam(handle_, "base_score", get<String>(model["base_score"]).c_str()));
    }
  }
  void SaveConfig(Json* out) const override {
#ifdef XGBOOST_USE_CUDA
    if (linear_) LOG(DEBUG) << "Coordinate descent on " << (ctx_.IsCUDA() ? "GPU" : "CPU");
#endif
    bst_ulong n;
    char const* bytes;
    Check(__real_XGBoosterSaveJsonConfig(handle_, &n, &bytes));
    *out = Json::Load({bytes, n});
    auto& learner = (*out)["learner"];
    auto& generic = learner["generic_param"];
    if (example_logistic_) {
      learner["objective"]["name"] = String{"mylogistic"};
      learner["learner_train_param"]["objective"] = String{"mylogistic"};
    }
    generic["seed"] = String{std::to_string(ctx_.seed)};
    generic["random_state"] = generic["seed"];
    auto& model = learner["learner_model_param"];
    if (!Initialized()) {
      model["num_feature"] = String{"0"};
      if (get<String>(model["boost_from_average"]) == "1") model["base_score"] = String{"[]"};
    }
  }

  bst_feature_t GetNumFeature() const override {
    if (!Initialized()) return 0;
    bst_ulong n;
    Check(__real_XGBoosterGetNumFeature(handle_, &n));
    return n;
  }
  void SetAttr(string const& key, string const& value) override {
    Check(__real_XGBoosterSetAttr(handle_, key.c_str(), value.c_str()));
  }
  bool GetAttr(string const& key, string* dst) const override {
    char const* value;
    int found;
    Check(__real_XGBoosterGetAttr(handle_, key.c_str(), &value, &found));
    if (found) *dst = value;
    return found;
  }
  bool DelAttr(string const& key) override {
    string value;
    if (!GetAttr(key, &value)) return false;
    Check(__real_XGBoosterSetAttr(handle_, key.c_str(), nullptr));
    return true;
  }
  vector<string> GetAttrNames() const override {
    bst_ulong n;
    char const** names;
    Check(__real_XGBoosterGetAttrNames(handle_, &n, &names));
    return Strings(names, n);
  }

  void SetFeatureNames(vector<string> const& names) override { SetInfo("feature_name", names); }
  void GetFeatureNames(vector<string>* names) const override { GetInfo("feature_name", names); }
  void SetFeatureTypes(vector<string> const& types) override { SetInfo("feature_type", types); }
  void GetFeatureTypes(vector<string>* types) const override { GetInfo("feature_type", types); }
  CatContainer const* Cats() const override { return &cats_; }

  Learner* Slice(bst_layer_t begin, bst_layer_t end, bst_layer_t step, bool* out) override {
    BoosterHandle sliced;
    int rc = __real_XGBoosterSlice(handle_, begin, end, step, &sliced);
    *out = rc == -2;
    if (*out) return nullptr;
    Check(rc);
    return AdoptBooster(sliced);
  }
  vector<string> DumpModel(FeatureMap const& fmap, bool stats, string format) override {
    char const* type[] = {"i", "q", "int", "float", "c"};
    vector<char const*> names, types;
    for (size_t f = 0; f < fmap.Size(); ++f) {
      names.push_back(fmap.Name(f));
      types.push_back(type[fmap.TypeOf(f)]);
    }
    bst_ulong n;
    char const** ptrs;
    Check(__real_XGBoosterDumpModelExWithFeatures(handle_, fmap.Size(), names.data(), types.data(),
                                                 stats, format.c_str(), &n, &ptrs));
    return Strings(ptrs, n);
  }
  XGBAPIThreadLocalEntry& GetThreadLocal() const override {
    thread_local XGBAPIThreadLocalEntry entry;
    return entry;
  }
  void Reset() override {
    Check(__real_XGBoosterReset(handle_));
#ifdef XGBOOST_USE_CUDA
    training_margins_ = HostDeviceVector<float>{};
#endif
    initialized_ = true;
  }
  Context const* Ctx() const override { return &ctx_; }
};

Learner* AdoptBooster(BoosterHandle handle) { return new BoosterImpl(handle); }

BoosterHandle Booster(BoosterHandle handle) {
  return handle ? static_cast<BoosterImpl*>(static_cast<Learner*>(handle))->Handle() : nullptr;
}
}  // namespace blood

Learner* Learner::Create(std::vector<std::shared_ptr<DMatrix>> const& cache) {
  std::vector<DMatrixHandle> mats;
  size_t targets = 0;
  for (auto const& d : cache) {
    if (!d) continue;
    targets = std::max<size_t>(targets, d->Info().labels.Shape(1));
    blood::Sync(d.get());
    mats.push_back(blood::Native(d.get()));
  }
  BoosterHandle out;
  blood::Check(__real_XGBoosterCreate(mats.data(), mats.size(), &out));
  return new blood::BoosterImpl(out, targets);
}
}  // namespace xgboost
