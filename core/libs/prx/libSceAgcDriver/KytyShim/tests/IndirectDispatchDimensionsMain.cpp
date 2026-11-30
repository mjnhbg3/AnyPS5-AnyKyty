#include <string_view>

extern "C" int RunKytyIndirectDispatchDimensionsTest(bool bulk_clear);

int main(int argc, char** argv) {
	return RunKytyIndirectDispatchDimensionsTest(argc == 2 && std::string_view(argv[1]) == "bulk-clear-readback");
}
