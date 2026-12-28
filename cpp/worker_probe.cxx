#include <iostream>
#include <string>
#include <vector>

#include "src/collective/comm_group.h"
#include "src/collective/tracker.h"
#include "src/common/type.h"
#include "xgboost/c_api.h"

int main(int argc, char** argv) {
  using namespace xgboost;
  using namespace xgboost::collective;
  if (argc == 1) {
    TrackerHandle h;
    char const* args;
    if (XGTrackerCreate(R"({"host":"127.0.0.1","port":0,"n_workers":3,"timeout":10})", &h)) {
      return 1;
    }
    auto failed = XGTrackerRun(h, "{}") || XGTrackerWorkerArgs(h, &args);
    if (!failed) {
      std::cout << args << std::endl;
      failed = XGTrackerWaitFor(h, "{}") != 0;
    }
    return XGTrackerFree(h) || failed;
  }
  std::string input;
  std::getline(std::cin, input);
  auto cfg = Json::Load(StringView{input});
  cfg["dmlc_task_id"] = String{std::string{argv[1]}};
  cfg["dmlc_timeout"] = Integer{8};
  std::unique_ptr<CommGroup> group{CommGroup::Create(cfg)};
  Context ctx;
  auto const& comm = group->Ctx(&ctx, DeviceOrd::CPU());
  int rank = comm.Rank(), world = comm.World();
  std::vector<int> received(world, -1);
  for (int i = 0; i < world; ++i) {
    if (i == rank) continue;
    SafeColl(comm.Chan(i)->SendAll(EraseType(common::Span<int const>{&rank, 1ul})));
    SafeColl(comm.Chan(i)->RecvAll(EraseType(common::Span<int>{&received[i], 1ul})));
  }
  SafeColl(comm.Block());
  received[rank] = rank;
  std::cout << rank;
  for (auto id : received) std::cout << " " << id;
  std::cout << std::endl;
  return 0;
}
